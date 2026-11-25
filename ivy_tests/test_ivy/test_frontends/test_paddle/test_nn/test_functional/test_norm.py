# global
from hypothesis import strategies as st

# local
import ivy_tests.test_ivy.helpers as helpers
from ivy_tests.test_ivy.helpers.testing_helpers import handle_frontend_test

from ivy_tests.test_ivy.test_functional.test_nn.test_norms import (
    _generate_data_layer_norm,
)

# --- Helpers --- #
# --------------- #


# Paddle names a layout by the input's rank; these are the names it accepts.
_CHANNEL_FIRST = {2: "NC", 3: "NCL", 4: "NCHW", 5: "NCDHW"}
_CHANNEL_LAST = {2: "NC", 3: "NLC", 4: "NHWC", 5: "NDHWC"}


@st.composite
def _batch_norm_helper(draw):
    # an input of rank 2 to 4, in channel-first or channel-last layout
    dtype, x, shape = draw(
        helpers.dtype_and_values(
            available_dtypes=helpers.get_dtypes("float"),
            min_num_dims=2,
            max_num_dims=4,
            min_dim_size=2,
            max_dim_size=4,
            min_value=-10,
            max_value=10,
            ret_shape=True,
        )
    )
    channel_last = draw(st.booleans())
    rank = len(shape)
    data_format = (_CHANNEL_LAST if channel_last else _CHANNEL_FIRST)[rank]
    channels = shape[-1] if data_format[-1] == "C" and rank > 2 else shape[1]
    # one running mean, running variance, weight and bias value per channel
    _, mean = draw(
        helpers.dtype_and_values(
            dtype=dtype, shape=(channels,), min_value=-5, max_value=5
        )
    )
    _, variance = draw(
        helpers.dtype_and_values(
            dtype=dtype, shape=(channels,), min_value=0.1, max_value=5
        )
    )
    _, weight_bias = draw(
        st.one_of(
            helpers.dtype_and_values(
                dtype=dtype * 2,
                shape=(channels,),
                min_value=-5,
                max_value=5,
                num_arrays=2,
            ),
            st.just(([None, None], [None, None])),
        )
    )
    return dtype, x[0], mean[0], variance[0], weight_bias, data_format


@st.composite
def _instance_norm_helper(draw):
    # Paddle's instance_norm takes channel-first input of rank 3 to 5
    dtype, x, shape = draw(
        helpers.dtype_and_values(
            available_dtypes=helpers.get_dtypes("float"),
            min_num_dims=3,
            max_num_dims=5,
            min_dim_size=2,
            max_dim_size=4,
            min_value=-10,
            max_value=10,
            ret_shape=True,
        )
    )
    _, weight_bias = draw(
        st.one_of(
            helpers.dtype_and_values(
                dtype=dtype * 2,
                shape=(shape[1],),
                min_value=-5,
                max_value=5,
                num_arrays=2,
            ),
            st.just(([None, None], [None, None])),
        )
    )
    return dtype, x[0], weight_bias, _CHANNEL_FIRST[len(shape)]


@st.composite
def _local_response_norm_helper(draw):
    # an input of rank 3 to 5, in channel-first or channel-last layout
    dtype, x, shape = draw(
        helpers.dtype_and_values(
            available_dtypes=helpers.get_dtypes("float"),
            min_num_dims=3,
            max_num_dims=5,
            min_dim_size=1,
            max_dim_size=5,
            min_value=-10,
            max_value=10,
            ret_shape=True,
        )
    )
    channel_last = draw(st.booleans())
    data_format = (_CHANNEL_LAST if channel_last else _CHANNEL_FIRST)[len(shape)]
    return dtype, x[0], data_format


# --- Main --- #
# ------------ #


# batch_norm
@handle_frontend_test(
    fn_tree="paddle.nn.functional.batch_norm",
    data=_batch_norm_helper(),
    training=st.booleans(),
    momentum=helpers.floats(min_value=0.5, max_value=0.99),
    epsilon=helpers.floats(min_value=1e-5, max_value=0.1),
)
def test_paddle_batch_norm(
    *,
    data,
    training,
    momentum,
    epsilon,
    test_flags,
    frontend,
    on_device,
    backend_fw,
    fn_tree,
):
    dtype, x, running_mean, running_var, weight_bias, data_format = data
    weight, bias = weight_bias
    helpers.test_frontend_function(
        input_dtypes=dtype,
        backend_to_test=backend_fw,
        frontend=frontend,
        test_flags=test_flags,
        on_device=on_device,
        fn_tree=fn_tree,
        atol=1e-3,
        rtol=1e-3,
        x=x,
        running_mean=running_mean,
        running_var=running_var,
        weight=weight,
        bias=bias,
        training=training,
        momentum=momentum,
        epsilon=epsilon,
        data_format=data_format,
    )


# instance_norm
@handle_frontend_test(
    fn_tree="paddle.nn.functional.instance_norm",
    data=_instance_norm_helper(),
    eps=helpers.floats(min_value=1e-5, max_value=0.1),
)
def test_paddle_instance_norm(
    *,
    data,
    eps,
    test_flags,
    frontend,
    on_device,
    backend_fw,
    fn_tree,
):
    dtype, x, weight_bias, data_format = data
    weight, bias = weight_bias
    helpers.test_frontend_function(
        input_dtypes=dtype,
        backend_to_test=backend_fw,
        frontend=frontend,
        test_flags=test_flags,
        on_device=on_device,
        fn_tree=fn_tree,
        atol=1e-3,
        rtol=1e-3,
        # keyword order must follow Paddle's signature: the harness also
        # passes the first few of these positionally
        x=x,
        running_mean=None,
        running_var=None,
        weight=weight,
        bias=bias,
        use_input_stats=True,
        momentum=0.9,
        eps=eps,
        data_format=data_format,
    )


# layer_norm
@handle_frontend_test(
    fn_tree="paddle.nn.functional.layer_norm",
    values_tuple=_generate_data_layer_norm(
        available_dtypes=helpers.get_dtypes("float"),
    ),
    eps=st.floats(min_value=0.01, max_value=0.1),
)
def test_paddle_layer_norm(
    *,
    values_tuple,
    normalized_shape,
    eps,
    test_flags,
    frontend,
    on_device,
    backend_fw,
    fn_tree,
):
    dtype, x, normalized_shape, scale, offset = values_tuple
    helpers.test_frontend_function(
        input_dtypes=dtype,
        backend_to_test=backend_fw,
        frontend=frontend,
        test_flags=test_flags,
        on_device=on_device,
        fn_tree=fn_tree,
        x=x[0],
        normalized_shape=normalized_shape,
        weight=scale[0],
        bias=offset[0],
        epsilon=eps,
    )


# local_response_norm
@handle_frontend_test(
    fn_tree="paddle.nn.functional.local_response_norm",
    data=_local_response_norm_helper(),
    size=helpers.ints(min_value=1, max_value=5),
    alpha=helpers.floats(min_value=1e-4, max_value=1e-2),
    beta=helpers.floats(min_value=0.5, max_value=1.0),
    k=helpers.floats(min_value=1.0, max_value=2.0),
)
def test_paddle_local_response_norm(
    *,
    data,
    size,
    alpha,
    beta,
    k,
    test_flags,
    frontend,
    on_device,
    backend_fw,
    fn_tree,
):
    dtype, x, data_format = data
    helpers.test_frontend_function(
        input_dtypes=dtype,
        backend_to_test=backend_fw,
        frontend=frontend,
        test_flags=test_flags,
        on_device=on_device,
        fn_tree=fn_tree,
        atol=1e-3,
        rtol=1e-3,
        x=x,
        size=size,
        alpha=alpha,
        beta=beta,
        k=k,
        data_format=data_format,
    )


# normalize
@handle_frontend_test(
    fn_tree="paddle.nn.functional.normalize",
    dtype_and_x_and_axis=helpers.arrays_and_axes(
        available_dtypes=helpers.get_dtypes(kind="valid"),
        num=1,
        return_dtype=True,
        force_int_axis=True,
    ),
    p=st.floats(min_value=0.1, max_value=2),
    negative_axis=st.booleans(),
)
def test_paddle_normalize(
    *,
    dtype_and_x_and_axis,
    p,
    negative_axis,
    test_flags,
    frontend,
    backend_fw,
    on_device,
    fn_tree,
):
    dtype, x, axis = dtype_and_x_and_axis
    if axis:
        axis = -axis if negative_axis else axis
    else:
        axis = 0
    helpers.test_frontend_function(
        input_dtypes=dtype,
        backend_to_test=backend_fw,
        frontend=frontend,
        test_flags=test_flags,
        on_device=on_device,
        fn_tree=fn_tree,
        x=x[0],
        p=p,
        axis=axis,
    )
