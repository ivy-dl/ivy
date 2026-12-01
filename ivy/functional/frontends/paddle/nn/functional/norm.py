# local
import ivy
from ivy.func_wrapper import with_supported_dtypes
from ivy.functional.frontends.paddle.func_wrapper import to_ivy_arrays_and_back


@to_ivy_arrays_and_back
@with_supported_dtypes({"2.6.0 and below": ("float32", "float64")}, "paddle")
def batch_norm(
    x,
    running_mean,
    running_var,
    weight=None,
    bias=None,
    training=False,
    momentum=0.9,
    epsilon=1e-05,
    data_format="NCHW",
    use_global_stats=None,
    name=None,
):
    # Paddle decides between batch statistics and the stored running statistics
    # with `use_global_stats`; when it is not given, it follows `training`.
    if use_global_stats is None:
        use_global_stats = not training
    # Paddle names layouts by rank ("NC", "NCL", "NCHW", "NHWC", ...); Ivy only
    # needs to know whether the channel axis comes second or last.
    ivy_data_format = "NCS" if data_format[1] == "C" else "NSC"
    out, _, _ = ivy.batch_norm(
        x,
        running_mean,
        running_var,
        offset=bias,
        scale=weight,
        training=not use_global_stats,
        eps=epsilon,
        data_format=ivy_data_format,
    )
    # While training, Paddle also updates the running statistics in place:
    #   running = momentum * running + (1 - momentum) * batch_statistic
    # Paddle's momentum weights the OLD value (Ivy's and PyTorch's weight the
    # new one), and Paddle uses the biased batch variance (divide by n, not
    # n - 1), so the update is written out here rather than taken from Ivy.
    if not use_global_stats:
        channel_axis = 1 if ivy_data_format == "NCS" else -1
        reduce_axes = tuple(
            i for i in range(len(x.shape)) if i != channel_axis % len(x.shape)
        )
        batch_mean = ivy.mean(x, axis=reduce_axes)
        batch_var = ivy.var(x, axis=reduce_axes)
        ivy.inplace_update(
            running_mean, momentum * running_mean + (1 - momentum) * batch_mean
        )
        ivy.inplace_update(
            running_var, momentum * running_var + (1 - momentum) * batch_var
        )
    return out


@to_ivy_arrays_and_back
@with_supported_dtypes({"2.6.0 and below": ("float32", "float64")}, "paddle")
def instance_norm(
    x,
    running_mean=None,
    running_var=None,
    weight=None,
    bias=None,
    use_input_stats=True,
    momentum=0.9,
    eps=1e-05,
    data_format="NCHW",
    name=None,
):
    # In eager mode Paddle always normalises each sample and channel with that
    # sample's own statistics; running_mean, running_var, use_input_stats and
    # momentum are accepted for API compatibility but do not change the result.
    out, _, _ = ivy.instance_norm(
        x,
        None,
        None,
        scale=weight,
        offset=bias,
        training=True,
        eps=eps,
        data_format="NCS",
    )
    return out


@to_ivy_arrays_and_back
@with_supported_dtypes({"2.6.0 and below": ("float32", "float64")}, "paddle")
def layer_norm(x, normalized_shape, weight=None, bias=None, epsilon=1e-05, name=None):
    return ivy.layer_norm(x, normalized_shape, scale=weight, offset=bias, eps=epsilon)


@to_ivy_arrays_and_back
@with_supported_dtypes({"2.6.0 and below": ("float32", "float64")}, "paddle")
def local_response_norm(
    x, size, alpha=0.0001, beta=0.75, k=1.0, data_format="NCHW", name=None
):
    # Ivy's local_response_norm takes 4-D channel-first input (and the
    # TensorFlow backend accepts nothing else), so move a channel-last axis to
    # position 1 and fold all spatial axes into one: (N, C, *S) -> (N, C, S, 1).
    # The norm only mixes channels at each position, so this does not change
    # the result.
    channel_last = data_format[-1] == "C"
    if channel_last:
        x = ivy.moveaxis(x, -1, 1)
    shape = x.shape
    x = ivy.reshape(x, (shape[0], shape[1], -1, 1))
    # Paddle divides the windowed sum of squares by `size` (average=True) and
    # calls the additive constant `k`; Ivy calls it `bias`.
    ret = ivy.local_response_norm(
        x, size, bias=k, alpha=alpha, beta=beta, average=True, data_format="NCHW"
    )
    ret = ivy.reshape(ret, shape)
    if channel_last:
        ret = ivy.moveaxis(ret, 1, -1)
    return ret


@to_ivy_arrays_and_back
@with_supported_dtypes({"2.6.0 and below": ("float32", "float64")}, "paddle")
def normalize(x, p=2, axis=1, epsilon=1e-12, name=None):
    if axis < 0:
        axis = ivy.get_num_dims(x) + axis
    return ivy.lp_normalize(x, p=p, axis=axis)
