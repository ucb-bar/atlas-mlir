from m2m.ir.cpu_reduction import default_x86_softmax
from m2m.ir.decompositions import build_softmax_body


def softmax_templates(x, axis):
    body = [build_softmax_body(x, dim=axis)]
    if axis == len(x.type.get_shape()) - 1 and str(x.type.element_type) == "f32":
        body.append(default_x86_softmax(x))
    return body
