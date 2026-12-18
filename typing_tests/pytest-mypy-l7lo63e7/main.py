from gt4py import next as gtx

class KDim(gtx.CartesianDimension, kind=gtx.DimensionKind.VERTICAL): ...

@gtx.field_operator(grid_type=None)
def foo(a: gtx.Field[gtx.Dims[KDim], gtx.int32]) -> gtx.Field[gtx.Dims[KDim], gtx.int32]:
    return a
