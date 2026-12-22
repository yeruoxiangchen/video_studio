"""Validate a small, vectorized subset of Python before storing or compiling an effect."""

import ast


def _names(text: str) -> frozenset[str]:
    return frozenset(text.split())


NUMPY = _names(
    """
    uint8 int16 int32 float32 float64 pi newaxis clip where select minimum maximum
    sin cos tan tanh exp sqrt floor ceil round abs arctan2 hypot power mod indices
    mgrid meshgrid linspace arange zeros zeros_like ones ones_like full full_like
    asarray array stack dstack concatenate repeat roll flip rot90 tile
    mean std sum min max reshape broadcast_to ascontiguousarray
"""
)
OPENCV = _names(
    """
    GaussianBlur blur medianBlur bilateralFilter Canny Sobel Laplacian filter2D
    remap resize warpAffine warpPerspective getRotationMatrix2D flip split merge
    cvtColor inRange add addWeighted subtract multiply convertScaleAbs threshold
    bitwise_not bitwise_and bitwise_or bitwise_xor dilate erode normalize
    applyColorMap circle rectangle line ellipse putText
    CV_32F CV_16S CV_8U INTER_LINEAR INTER_NEAREST INTER_AREA INTER_CUBIC
    BORDER_REFLECT BORDER_REFLECT_101 BORDER_REPLICATE BORDER_CONSTANT BORDER_WRAP
    COLOR_BGR2GRAY COLOR_GRAY2BGR COLOR_BGR2HSV COLOR_HSV2BGR COLOR_BGR2RGB COLOR_RGB2BGR
    COLOR_BGR2LAB COLOR_LAB2BGR THRESH_BINARY THRESH_BINARY_INV NORM_MINMAX LINE_AA
    FONT_HERSHEY_SIMPLEX COLORMAP_JET COLORMAP_TURBO COLORMAP_INFERNO COLORMAP_HOT
"""
)
METHODS = _names("astype clip copy reshape mean min max sum std round squeeze")
BUILTINS = _names("abs min max int float round len range")
NODES = (
    ast.For,
    ast.Assign,
    ast.AugAssign,
    ast.If,
    ast.IfExp,
    ast.Return,
    ast.Expr,
    ast.Pass,
    ast.Name,
    ast.Load,
    ast.Store,
    ast.Constant,
    ast.List,
    ast.Tuple,
    ast.Subscript,
    ast.Slice,
    ast.Attribute,
    ast.Call,
    ast.keyword,
    ast.BinOp,
    ast.UnaryOp,
    ast.BoolOp,
    ast.Compare,
    ast.operator,
    ast.unaryop,
    ast.boolop,
    ast.cmpop,
)


def parse_effect(code: str) -> ast.FunctionDef:
    try:
        body = ast.parse(code).body
    except (SyntaxError, RecursionError, ValueError) as exc:
        raise ValueError("effect 的 Python 语法错误。") from exc
    if len(body) != 1 or not isinstance(body[0], ast.FunctionDef):
        raise ValueError("逐帧代码只能定义 effect(frame, t)。")
    fn = body[0]
    sig = fn.args
    if (
        fn.name != "effect"
        or [a.arg for a in sig.args] != ["frame", "t"]
        or sig.defaults
        or sig.vararg
        or sig.kwarg
        or sig.posonlyargs
        or sig.kwonlyargs
        or any(a.annotation for a in sig.args)
        or fn.returns
        or fn.decorator_list
        or fn.type_params
    ):
        raise ValueError("请严格使用 def effect(frame, t):，省略注解和装饰器。")
    nodes = [node for stmt in fn.body for node in ast.walk(stmt)]
    if len(nodes) > 700 or not any(isinstance(n, ast.Return) for n in nodes):
        raise ValueError("effect 需要简短的向量化计算和 return。")
    assigned = {n.id for n in nodes if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)}
    loops = [n for n in nodes if isinstance(n, ast.For)]
    if loops:
        steps = loops[0].iter
        if not (
            len(loops) == 1
            and "range" not in assigned
            and isinstance(steps, ast.Call)
            and isinstance(steps.func, ast.Name)
            and steps.func.id == "range"
            and not steps.keywords
            and len(steps.args) == 1
            and isinstance(steps.args[0], ast.Constant)
            and type(steps.args[0].value) is int
            and 1 <= steps.args[0].value <= 64
        ):
            raise ValueError("每帧只允许一个 for i in range(N)，N 是 1 至 64 的整数常量。")
    unqualified = (NUMPY | OPENCV) - BUILTINS - assigned
    for n in nodes:
        if not isinstance(n, NODES):
            raise ValueError(f"effect 不支持 {type(n).__name__}，请用向量化计算。")
        if isinstance(n, ast.Name) and (
            n.id.startswith("_") or (isinstance(n.ctx, ast.Store) and n.id in {"np", "cv2"})
        ):
            raise ValueError("不能修改库或引用私有变量。")
        if isinstance(n, ast.keyword) and (not n.arg or n.arg.startswith("_")):
            raise ValueError("请直接写出具名参数。")
        if isinstance(n, ast.Attribute):
            namespace = n.value.id if isinstance(n.value, ast.Name) else ""
            allowed = {"np": NUMPY, "cv2": OPENCV}.get(
                namespace, METHODS | {"shape", "dtype", "ndim"}
            )
            if n.attr not in allowed or isinstance(n.ctx, ast.Store):
                raise ValueError(f"effect 不支持属性 {n.attr[:48]}。")
        if isinstance(n, ast.Name) and n.id in unqualified:
            prefix = "np" if n.id in NUMPY else "cv2"
            raise ValueError(f"请写 {prefix}.{n.id}，不能省略库名。")
        if (
            isinstance(n, ast.Call)
            and isinstance(n.func, ast.Attribute)
            and n.func.attr in {"uint8", "float32", "int32", "float64", "int16"}
            and len(n.args) > 1
        ):
            raise ValueError("数值类型只接收一个值。颜色直接用三元组 (B,G,R)，删去多余的类型转换。")
        if isinstance(n, ast.Call) and not (
            isinstance(n.func, ast.Attribute)
            or isinstance(n.func, ast.Name)
            and n.func.id in BUILTINS
        ):
            raise ValueError("只可调用允许的 NumPy、OpenCV、数组和数值函数。")
    return fn
