"""Read names and dictionary boundaries from a bounded torch.save header.

Only literal strings, short string sequences and named dictionaries carry information here.
Globals are *names*, never imported. Calls, tensors and object construction
are opaque. No unpickler, persistent IDs, extension registry or storage reads.
"""

import io
import pickletools
import struct
from collections.abc import Mapping

WEIGHTS = (
    "model",
    "state_dict",
    "model_state_dict",
    "weights",
    "model_state",
    "network_state_dict",
)
CONFIGS = ("config", "model_config", "model_args", "model_kwargs")


class _Instance:
    module = False
    heads = None


def model_heads(record):
    """Inspect only the native module state or a unique constructor accepted by _payload."""
    if isinstance(record, _Instance) and record.module:
        return record.heads
    if not isinstance(record, Mapping):
        return None
    configs = []
    for item in (record, record.get("model")):
        if not isinstance(item, Mapping):
            continue
        for key in WEIGHTS:
            module = item.get(key)
            if isinstance(module, _Instance) and module.module:
                return module.heads
        configs.extend(cfg for _, cfg in constructors(item) if isinstance(cfg, Mapping) and cfg)
    return configs[0].get("heads") if len(configs) == 1 else None


def constructors(record):
    """Only explicit model constructor fields, never a whole trainer config."""
    for key in CONFIGS:
        if key in record:
            yield key, record[key]
    if "state_dict" in record:
        for trainer_key in ("hyper_parameters", "hparams"):
            params = record.get(trainer_key)
            if isinstance(params, Mapping):
                for key in ("model_config", "model_args", "model_kwargs"):
                    if key in params:
                        yield key, params[key]


def nequip_training(record):
    """Recognize an actual NequIP Lightning record, not a matching string."""
    if not isinstance(record, Mapping):
        return None
    params = record.get("hyper_parameters")
    if not isinstance(params, Mapping):
        return None
    info = params.get("info_dict")
    if not isinstance(info, Mapping) or not isinstance(info.get("versions"), Mapping):
        return None
    module = info.get("training_module")
    if isinstance(module, Mapping):
        target = module.get("_target_")
        if (
            isinstance(target, str)
            and target.startswith("nequip.train.")
            and target.endswith("LightningModule")
        ):
            return info
    return None


def model_fields(record):
    """Use only the model namespaces accepted by _weights._payload.

    Also used for live state dictionaries. A key in a scheduler, data pipeline
    or optimizer must not supply the architecture or choose the adapter.
    """
    words = set()
    for item in (record, record.get("model")):
        if not isinstance(item, Mapping):
            continue
        words.update(k for k in item if isinstance(k, str) and k not in CONFIGS)
        for key in WEIGHTS:
            payload = item.get(key)
            if isinstance(payload, _Instance) and payload.module:
                return None
            if isinstance(payload, Mapping):
                words.update(k for k in payload if isinstance(k, str))
        for name, cfg in constructors(item):
            if not isinstance(cfg, Mapping) or not cfg:
                continue
            words.add(name)
            words.update(k for k in ("num_convolution_layer", "is_train_bec") if k in cfg)
            if isinstance(cfg.get("_target_"), str):
                words.add(cfg["_target_"])
    return words


def _record(stream, words):
    # Track the *shape* of the operand stack to distinguish keys from values.
    # Retain only short sequences of literal strings, never arbitrary containers.
    stack, marks, memo = [], [], {}
    for op, arg, _ in pickletools.genops(stream):
        if len(stack) + len(memo) + len(marks) > 131072:
            raise ValueError("oversize pickle metadata")
        name = op.name
        if name == "STOP":
            return stack[-1]
        if name == "MARK":
            marks.append(len(stack))
            continue
        if name in ("PUT", "BINPUT", "LONG_BINPUT", "MEMOIZE"):
            memo[len(memo) if name == "MEMOIZE" else arg] = stack[-1]
            continue
        if name in ("GET", "BINGET", "LONG_BINGET"):
            stack.append(memo[arg])
            continue
        if name == "DUP":
            stack.append(stack[-1])
            continue
        if pickletools.markobject in op.stack_before:
            start = marks.pop() - op.stack_before.index(pickletools.markobject)
        else:
            start = len(stack) - len(op.stack_before)
        if start < 0:
            raise ValueError("invalid pickle stack")
        value = None
        if isinstance(arg, str) and len(arg) <= 512 and name != "PERSID":
            value = arg
            words.add(arg)
        elif name == "STACK_GLOBAL":
            if all(isinstance(v, str) and len(v) <= 256 for v in stack[-2:]):
                value = " ".join(stack[-2:])
        elif name in ("NEWOBJ", "NEWOBJ_EX"):
            value = _Instance()
        elif name == "BUILD":
            value, state = stack[-2:]
            if isinstance(value, _Instance) and isinstance(state, dict):
                value.module = {"_parameters", "_buffers", "_modules"} <= state.keys()
                if value.module:
                    value.heads = state.get("heads")
        elif name in (
            "EMPTY_LIST",
            "LIST",
            "APPEND",
            "APPENDS",
            "TUPLE",
            "TUPLE1",
            "TUPLE2",
            "TUPLE3",
        ):
            # APPENDS can extend a memoized list in several batches. Invalidate
            # the entire sequence on overflow or a non-string, including aliases.
            append = name in ("APPEND", "APPENDS")
            value = stack[start] if append else []
            if isinstance(value, list):
                first = start + int(append)
                if len(value) + len(stack) - first > 256 or not all(
                    isinstance(stack[i], str) for i in range(first, len(stack))
                ):
                    value[:] = [None]
                else:
                    value.extend(stack[first:])
        elif name == "REDUCE" and stack[-2] == "collections OrderedDict":
            value = {}
        elif name in ("EMPTY_DICT", "DICT", "SETITEM", "SETITEMS"):
            insert = name.startswith("SETITEM")
            value = stack[start] if insert else {}
            if isinstance(value, dict):
                for i in range(start + int(insert), len(stack), 2):
                    if isinstance(stack[i], str):
                        value[stack[i]] = stack[i + 1]
        del stack[start:]
        if op.stack_after:
            stack.append(value)


def inspect_pickle(data):
    """Return names, module evidence, completeness, Lightning evidence and head hints."""
    stream, words = io.BytesIO(data), set()
    try:
        # The old non-ZIP torch.save format prefixes three header pickles.
        for _ in range(4):
            root = _record(stream, words)
            if stream.tell() == len(data):
                break
    except (ValueError, OverflowError, IndexError, KeyError, struct.error, AssertionError):
        return words, False, False, False, None
    heads = model_heads(root)
    if isinstance(root, dict):
        fields = model_fields(root)
        if fields is not None:
            return fields, False, True, nequip_training(root) is not None, heads
        return words, True, True, False, heads
    return words, isinstance(root, _Instance) and root.module, True, False, heads
