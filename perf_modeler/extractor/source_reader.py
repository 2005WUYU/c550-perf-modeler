"""Read tensor expressions as an AST and apply them to the symbolic PyTorch API."""

import ast
import inspect
import math
import operator
from types import SimpleNamespace

from .pytorch_extractor import SYMBOLIC_DIST, SYMBOLIC_F, SYMBOLIC_NN, SYMBOLIC_TORCH, TracerTensor
from .collective_ops import ProcessGroup, Work

_MATH = SimpleNamespace(sqrt=math.sqrt, ceil=math.ceil, floor=math.floor, prod=math.prod, pi=math.pi)
_MODULES = {
    "torch": SYMBOLIC_TORCH,
    "torch.nn": SYMBOLIC_NN,
    "torch.nn.functional": SYMBOLIC_F,
    "torch.distributed": SYMBOLIC_DIST,
    "torch.distributed.nn": SYMBOLIC_DIST.nn,
    "torch.distributed.nn.functional": SYMBOLIC_DIST.nn.functional,
    "math": _MATH,
}
_SYMBOLS = {"torch": SYMBOLIC_TORCH, "F": SYMBOLIC_F, "dist": SYMBOLIC_DIST, "math": _MATH}
_BINARY = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
           ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv, ast.Pow: operator.pow,
           ast.MatMult: operator.matmul, ast.Mod: operator.mod}
_COMPARE = {ast.Lt: operator.lt, ast.LtE: operator.le, ast.Gt: operator.gt, ast.GtE: operator.ge,
            ast.Eq: operator.eq, ast.NotEq: operator.ne}


def _unsupported(node, message=None):
    return ValueError(f"第 {node.lineno} 行：{message or '暂未支持 ' + type(node).__name__}")


def _attribute(value, name, node):
    if value is SYMBOLIC_TORCH and name == "_grouped_mm":
        return value._grouped_mm
    if any(value is ns for ns in (SYMBOLIC_TORCH.ops, SYMBOLIC_TORCH.ops._moe_C, SYMBOLIC_TORCH.ops.vllm)):
        if name in vars(value):
            return vars(value)[name]
    if name.startswith("_"):
        raise _unsupported(node, f"不支持的属性 {name}")
    if any(value is library for library in (*_MODULES.values(), SYMBOLIC_DIST.ReduceOp, SYMBOLIC_DIST.group)):
        if name != "Tensor" and hasattr(value, name):
            return getattr(value, name)
    if (isinstance(value, ProcessGroup) and name == "size") or (isinstance(value, Work) and name == "wait"):
        return getattr(value, name)
    if isinstance(value, TracerTensor) and (name in {"dtype", "device", "shape"} or name in vars(TracerTensor)):
        return getattr(value, name)
    if isinstance(value, tuple) and name in {"values", "indices"} and hasattr(value, name):
        return getattr(value, name)
    raise _unsupported(node, f"未建模的属性 {name}")


def _imports(node, env):
    for alias in node.names:
        if isinstance(node, ast.Import):
            if alias.name not in _MODULES:
                raise _unsupported(node, f"符号库不包含 {alias.name}")
            root = alias.name.split(".")[0]
            env[alias.asname or root] = _MODULES[alias.name if alias.asname else root]
        else:
            if node.level or node.module not in _MODULES:
                raise _unsupported(node, f"符号库不包含 {node.module}")
            env[alias.asname or alias.name] = _attribute(_MODULES[node.module], alias.name, node)


def _expr(node, env):
    def read(child):
        return _expr(child, env)

    if isinstance(node, ast.Name):
        if node.id not in env:
            raise _unsupported(node, f"未定义的名字 {node.id}")
        return env[node.id]
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Attribute):
        return _attribute(read(node.value), node.attr, node)
    if isinstance(node, (ast.Tuple, ast.List)):
        values = []
        for child in node.elts:
            if isinstance(child, ast.Starred):
                values.extend(read(child.value))
            else:
                values.append(read(child))
        return tuple(values)
    if isinstance(node, ast.Slice):
        return slice(*(read(x) if x is not None else None for x in (node.lower, node.upper, node.step)))
    if isinstance(node, ast.Subscript):
        return read(node.value)[read(node.slice)]
    if isinstance(node, ast.BinOp) and type(node.op) in _BINARY:
        return _BINARY[type(node.op)](read(node.left), read(node.right))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
        value = read(node.operand)
        return -value if isinstance(node.op, ast.USub) else value
    if isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in _COMPARE:
        return _COMPARE[type(node.ops[0])](read(node.left), read(node.comparators[0]))
    if isinstance(node, ast.IfExp):
        return read(node.body if read(node.test) else node.orelse)
    if isinstance(node, ast.Call):
        target = read(node.func)
        if not callable(target) or isinstance(target, type):
            raise _unsupported(node, "需要符号张量操作")
        if any(k.arg is None or k.arg.startswith("_") for k in node.keywords):
            raise _unsupported(node, "不支持此调用的关键字")
        args = []
        for arg in node.args:
            if isinstance(arg, ast.Starred):
                args.extend(read(arg.value))
            else:
                args.append(read(arg))
        return target(*args, **{k.arg: read(k.value) for k in node.keywords})
    raise _unsupported(node)


def _assign(node, value, env):
    if isinstance(node, ast.Name):
        env[node.id] = value
    elif isinstance(node, ast.Subscript):
        target = _expr(node.value, env)
        if not isinstance(target, TracerTensor):
            raise _unsupported(node, "下标写回需要张量目标")
        target[_expr(node.slice, env)] = value
    elif isinstance(node, (ast.Tuple, ast.List)) and len(node.elts) == len(value):
        for target, item in zip(node.elts, value):
            _assign(target, item, env)
    else:
        raise _unsupported(node, "赋值目标需要是名字或等长的解包序列")


class _TensorFunction:
    def __init__(self, node, symbols):
        self.node, self.symbols = node, symbols
        self.__name__ = node.name
        parameters = []
        args = node.args
        ordinary = [*args.posonlyargs, *args.args]
        defaults_from = len(ordinary) - len(args.defaults)
        for i, arg in enumerate(ordinary):
            default = inspect.Parameter.empty if i < defaults_from else ast.literal_eval(args.defaults[i - defaults_from])
            parameters.append(inspect.Parameter(arg.arg, inspect.Parameter.POSITIONAL_OR_KEYWORD, default=default))
        for arg, default in zip(args.kwonlyargs, args.kw_defaults):
            value = inspect.Parameter.empty if default is None else ast.literal_eval(default)
            parameters.append(inspect.Parameter(arg.arg, inspect.Parameter.KEYWORD_ONLY, default=value))
        if args.vararg or args.kwarg:
            raise _unsupported(node, "请声明张量的参数名")
        self.__signature__ = inspect.Signature(parameters)

    def __call__(self, *args, **kwargs):
        bound = self.__signature__.bind(*args, **kwargs)
        bound.apply_defaults()
        env = {**self.symbols, **bound.arguments}
        value = self._statements(self.node.body, env)
        if value is None:
            raise ValueError(f"函数 {self.__name__} 缺少返回张量")
        return value

    def _statements(self, statements, env):
        for statement in statements:
            if isinstance(statement, ast.Return):
                return _expr(statement.value, env)
            if isinstance(statement, ast.Assign):
                value = _expr(statement.value, env)
                for target in statement.targets:
                    _assign(target, value, env)
            elif isinstance(statement, ast.AnnAssign):
                _assign(statement.target, _expr(statement.value, env), env)
            elif isinstance(statement, (ast.Import, ast.ImportFrom)):
                _imports(statement, env)
            elif isinstance(statement, ast.Expr):
                _expr(statement.value, env)
            elif isinstance(statement, ast.If):
                branch = statement.body if _expr(statement.test, env) else statement.orelse
                value = self._statements(branch, env)
                if value is not None:
                    return value
            else:
                raise _unsupported(statement)
        return None


def read_tensor_function(source, name=None):
    """Resolve tensor functions and import aliases without executing the Python module."""
    tree = ast.parse(source)
    symbols = dict(_SYMBOLS)
    functions = {}
    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            _imports(node, symbols)
        elif isinstance(node, ast.FunctionDef):
            if node.decorator_list:
                raise _unsupported(node, "符号读取暂未实现函数装饰器")
            functions[node.name] = _TensorFunction(node, symbols)
        elif isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
            continue
        elif isinstance(node, ast.Assign):
            literal = ast.literal_eval(node.value)
            for target in node.targets:
                _assign(target, literal, symbols)
        else:
            raise _unsupported(node)
    symbols.update(functions)
    if name:
        if name in functions:
            return functions[name]
        raise ValueError(f"未找到函数 {name}")
    if len(functions) == 1:
        return next(iter(functions.values()))
    raise ValueError("请指定要建模的函数名")
