import equinox as eqx
import jax
import jax.numpy as jnp
import lineax as lx

from .utils import asarray_inexact, errorif


def approx_df(
    x: jax.Array, f: jax.Array, method: str = "cubic", axis: int = -1, **kwargs
):
    """Approximates first derivatives using cubic spline interpolation.

    Parameters
    ----------
    x : ndarray, shape(Nx,)
        coordinates of known function values ("knots")
    f : ndarray
        Known function values. Should have length ``Nx`` along axis=axis
    method : str
        method of approximation

        - ``'cubic'``: C1 cubic splines (aka local splines)
        - ``'cubic2'``: C2 cubic splines. Can also pass kwarg ``bc_type``, same as
          ``scipy.interpolate.CubicSpline``
        - ``'catmull-rom'``: C1 cubic centripetal "tension" splines
        - ``'cardinal'``: C1 cubic general tension splines. If used, can also pass
          keyword parameter ``c`` in float[0,1] to specify tension
        - ``'monotonic'``: C1 cubic splines that attempt to preserve monotonicity in the
          data, and will not introduce new extrema in the interpolated points
        - ``'monotonic-0'``: same as ``'monotonic'`` but with 0 first derivatives at
          both endpoints
        - ``'akima'``: C1 cubic splines that appear smooth and natural

    axis : int
        Axis along which f is varying.

    Returns
    -------
    df : ndarray, shape(f.shape)
        First derivative of f with respect to x.

    """
    if method == "cubic":
        out = _cubic1(x, f, axis)
    elif method == "cubic2":
        bc_type = kwargs.get("bc_type", "not-a-knot")
        bc, dtype = _validate_bc(bc_type, f.shape[:axis] + f.shape[axis + 1 :], f.dtype)
        out = _cubic2(x, f, axis, bc=bc, dtype=dtype)
    elif method == "cardinal":
        out = _cardinal(x, f, axis, c=kwargs.get("c", 0))
    elif method == "catmull-rom":
        out = _cardinal(x, f, axis, c=0)
    elif method == "monotonic":
        if jnp.iscomplexobj(f):
            # make real and imag part monotonic separately.
            out1 = _monotonic(x, f.real, axis, False)
            out2 = _monotonic(x, f.imag, axis, False)
            out = out1 + 1j * out2
        else:
            out = _monotonic(x, f, axis, False)
    elif method == "monotonic-0":
        if jnp.iscomplexobj(f):
            # make real and imag part monotonic separately.
            out1 = _monotonic(x, f.real, axis, True)
            out2 = _monotonic(x, f.imag, axis, True)
            out = out1 + 1j * out2
        else:
            out = _monotonic(x, f, axis, True)
    elif method == "akima":
        out = _akima(x, f, axis)
    elif method in ("nearest", "linear"):
        out = jnp.zeros_like(f)
    else:
        raise ValueError(f"got unknown method {method}")
    return out


@eqx.filter_jit
def _cubic1(x, f, axis):
    dx = jnp.diff(x)
    df = jnp.diff(f, axis=axis)
    dxi = jnp.where(dx == 0, 0, 1 / dx)
    if df.ndim > dxi.ndim:
        dxi = jnp.expand_dims(dxi, tuple(range(1, df.ndim)))
        dxi = jnp.moveaxis(dxi, 0, axis)
    df = dxi * df
    fx = jnp.concatenate(
        [
            jnp.take(df, jnp.array([0]), axis, mode="wrap"),
            1
            / 2
            * (
                jnp.take(df, jnp.arange(0, df.shape[axis] - 1), axis, mode="wrap")
                + jnp.take(df, jnp.arange(1, df.shape[axis]), axis, mode="wrap")
            ),
            jnp.take(df, jnp.array([-1]), axis, mode="wrap"),
        ],
        axis=axis,
    )
    return fx


def _validate_bc(bc_type, expected_deriv_shape, dtype):
    if isinstance(bc_type, str):
        if bc_type == "periodic":
            return ("periodic", "periodic"), dtype # special string marker
        bc_type = (bc_type, bc_type)

    else:
        errorif(
            len(bc_type) != 2,
            ValueError,
            "`bc_type` must contain 2 elements to specify start and end conditions.",
        )

        errorif(
            "periodic" in bc_type,
            ValueError,
            "'periodic' `bc_type` is defined for both "
            + "curve ends and cannot be used with other "
            + "boundary conditions.",
        )

    validated_bc = []
    for bc in bc_type:
        if isinstance(bc, str):
            if bc == "clamped":
                validated_bc.append((1, jnp.zeros(expected_deriv_shape)))
            elif bc == "natural":
                validated_bc.append((2, jnp.zeros(expected_deriv_shape)))
            elif bc in ["not-a-knot", "periodic"]:
                validated_bc.append(bc)
            else:
                raise ValueError(f"bc_type={bc} is not allowed.")
        else:
            try:
                deriv_order, deriv_value = bc
            except Exception as e:
                raise ValueError(
                    "A specified derivative value must be "
                    "given in the form (order, value)."
                ) from e

            if deriv_order not in [1, 2]:
                raise ValueError("The specified derivative order must be 1 or 2.")

            deriv_value = asarray_inexact(deriv_value)
            dtype = jnp.promote_types(dtype, deriv_value.dtype)
            if deriv_value.shape != expected_deriv_shape:
                raise ValueError(
                    "`deriv_value` shape {} is not the expected one {}.".format(
                        deriv_value.shape, expected_deriv_shape
                    )
                )
            validated_bc.append((deriv_order, deriv_value))
    return validated_bc, dtype


@eqx.filter_jit
def _cubic2(x, f, axis, bc, dtype):
    f = f.astype(dtype)
    f = jnp.moveaxis(f, axis, 0)
    dx = jnp.diff(x)
    df = jnp.diff(f, axis=0)
    dxr = dx.reshape([dx.shape[0]] + [1] * (f.ndim - 1))
    dxi = jnp.where(dxr == 0, 0, 1 / jnp.where(dxr == 0, 1, dxr))
    df = dxi * df
    n = len(f)

    # If bc is 'not-a-knot' this change is just a convention.
    # If bc is 'periodic' then we already checked that y[0] == y[-1],
    # and the spline is just a constant, we handle this case in the
    # same way by setting the first derivatives to slope, which is 0.
    if n == 2:
        if bc[0] in ["not-a-knot", "periodic"]:
            bc[0] = (1, df[0])
        if bc[1] in ["not-a-knot", "periodic"]:
            bc[1] = (1, df[0])

    # This is a special case, when both conditions are 'not-a-knot'
    # and n == 3. In this case 'not-a-knot' can't be handled regularly
    # as the both conditions are identical. We handle this case by
    # constructing a parabola passing through given points.
    if n == 3 and bc[0] == "not-a-knot" and bc[1] == "not-a-knot":
        A = jnp.zeros((3, 3))  # This is a standard matrix.
        b = jnp.empty((3,) + f.shape[1:], dtype=dtype)

        A = A.at[0, 0].set(1)
        A = A.at[0, 1].set(1)
        A = A.at[1, 0].set(dx[1])
        A = A.at[1, 1].set(2 * (dx[0] + dx[1]))
        A = A.at[1, 2].set(dx[0])
        A = A.at[2, 1].set(1)
        A = A.at[2, 2].set(1)

        b = b.at[0].set(2 * df[0])
        b = b.at[1].set(3 * (dxr[0] * df[1] + dxr[1] * df[0]))
        b = b.at[2].set(2 * df[1])

        solve = lambda b: jnp.linalg.solve(A, b)
        fx = jnp.vectorize(solve, signature="(n)->(n)")(b.T).T
        fx = jnp.moveaxis(fx, 0, axis)


    elif bc[0] == "periodic":
        # Due to the periodicity, and because y[-1] = y[0], the
        # linear system has (n-1)=k unknowns/equations instead of n:
        k = n - 1

        # Also, due to the periodicity, the system is not tri-diagonal.
        # We need to compute a "condensed" matrix of shape (n-2, n-2).
        # See https://web.archive.org/web/20151220180652/http://www.cfm.brown.edu/people/gk/chap6/node14.html
        # for more explanations.
        # The condensed matrix is obtained by removing the last column
        # and last row of the (n-1, n-1) system matrix. The removed
        # values are saved in scalar variables with the (n-1, n-1)
        # system matrix indices forming their names:

        # kxk system in banded format (scipy indexing)
        # A_band[0, j] = A[j-1, j] (upper diagonal)
        # A_band[1, j] = A[j, j] (main diagonal)
        # A_band[2, j] = A[j+1, j] (lower diagonal)
        A_band = jnp.zeros((3, k), dtype=x.dtype)

        # Interior equations (rows 1 to k-2)
        # scipy: A[1, 1:k-1] = 2*(dx[:k-2] + dx[1:k-1])
        A_band = A_band.at[1, 1 : k - 1].set(2 * (dx[: k - 2] + dx[1 : k - 1]))
        A_band = A_band.at[0, 2:k].set(dx[: k - 2])  # upper diag for interior
        A_band = A_band.at[2, 0 : k - 2].set(dx[1 : k - 1])  # lower diag for interior

        # Row 0 (first periodic equation): wrap-around
        A_band = A_band.at[1, 0].set(2 * (dx[-1] + dx[0]))
        A_band = A_band.at[0, 1].set(dx[0])
        # A[0, k-1] = dx[-1] is corner element (handled below)

        # Row k-1 (last periodic equation): wrap-around
        A_band = A_band.at[1, k - 1].set(2 * (dx[k - 2] + dx[k - 1]))
        A_band = A_band.at[2, k - 2].set(dx[k - 1])

        b = jnp.zeros((k,) + f.shape[1:], dtype=dtype)
        b = b.at[0].set(3 * (dxr[0] * df[-1] + dxr[-1] * df[0]))
        b = b.at[1 : k - 1].set(
            3 * (dxr[1 : k - 1] * df[: k - 2] + dxr[: k - 2] * df[1 : k - 1])
        )
        b = b.at[k - 1].set(3 * (dxr[k - 1] * df[k - 2] + dxr[k - 2] * df[k - 1]))

        # Corner values
        a_0_km1 = dx[-1] # upper-right corner
        a_km1_0 = dx[k - 2] # lower-left corner
        a_km1_km1 = A_band[1, k - 1] 
        a_km1_km2 = A_band[2, k - 2] 
        a_km2_km1 = A_band[0, k - 1] 

        # Condensed system: remove last row/column
        Ac_band = A_band[:, : k - 1]

        # tridiag
        diag_c = Ac_band[1, :] # length k-1
        upper_c = Ac_band[0, 1:] # length k-2
        lower_c = Ac_band[2, : k - 2] # length k-2

        b1 = b[: k - 1].copy()
        b2 = jnp.zeros((k - 1,), dtype=dtype)
        b2 = b2.at[0].set(-a_0_km1) # from A[0, k-1]
        b2 = b2.at[-1].set(-a_km2_km1) # from A[k-2, k-1]

        # dtype handline
        dtype_solve = jnp.result_type(diag_c, lower_c, upper_c, b1)
        diag_c = diag_c.astype(dtype_solve)
        lower_c = lower_c.astype(dtype_solve)
        upper_c = upper_c.astype(dtype_solve)
        b1 = b1.astype(dtype_solve)
        b2 = b2.astype(dtype_solve)

        A_c = lx.TridiagonalLinearOperator(diag_c, lower_c, upper_c)

        # Solve A_c @ s1 = b1 and A_c @ s2 = b2
        solve_tridiag = lambda rhs: lx.linear_solve(A_c, rhs, lx.Tridiagonal()).value
        s1 = jnp.vectorize(solve_tridiag, signature="(n)->(n)")(b1.T).T
        s2 = solve_tridiag(b2)

        # Compute s[k-1] from the last equation of k system:
        # a_km1_0 * s[0] + a_km1_km2 * s[k-2] + a_km1_km1 * s[k-1] = b[k-1]
        # With s[0:k-1] = s1 + s[k-1] * s2:
        # a_km1_0 * (s1[0] + s[k-1]*s2[0]) + a_km1_km2 * (s1[-1] + s[k-1]*s2[-1])
        #     + a_km1_km1 * s[k-1] = b[k-1]
        s_km1_numer = b[-1] - a_km1_0 * s1[0] - a_km1_km2 * s1[-1]
        s_km1_denom = a_km1_km1 + a_km1_0 * s2[0] + a_km1_km2 * s2[-1]
        s_km1 = s_km1_numer / s_km1_denom

        # Recover full solution: s[0:k-1] = s1 + s_km1 * s2
        if s1.ndim > 1:
            s_interior = s1 + s_km1[None, :] * s2[:, None]
        else:
            s_interior = s1 + s_km1 * s2

        # Build full derivative array: [s[0], ..., s[k-1], s[n-1]=s[0]]
        fx = jnp.zeros((n,) + f.shape[1:], dtype=dtype)
        fx = fx.at[: k - 1].set(s_interior)
        fx = fx.at[k - 1].set(s_km1)
        fx = fx.at[-1].set(fx[0])  # s[n-1] = s[0] by periodicity
        fx = jnp.moveaxis(fx, 0, axis)

    else:
        # Find derivative values at each x[i] by solving a tridiagonal
        # system.
        diag = jnp.zeros(n, dtype=x.dtype)
        diag = diag.at[1:-1].set(2 * (dx[:-1] + dx[1:]))
        upper_diag = jnp.zeros(n - 1, dtype=x.dtype)
        upper_diag = upper_diag.at[1:].set(dx[:-1])
        lower_diag = jnp.zeros(n - 1, dtype=x.dtype)
        lower_diag = lower_diag.at[:-1].set(dx[1:])
        b = jnp.zeros((n,) + f.shape[1:], dtype=dtype)
        b = b.at[1:-1].set(3 * (dxr[1:] * df[:-1] + dxr[:-1] * df[1:]))

        bc_start, bc_end = bc

        if bc_start == "not-a-knot":
            d = x[2] - x[0]
            diag = diag.at[0].set(dx[1])
            upper_diag = upper_diag.at[0].set(d)
            b = b.at[0].set(
                ((dxr[0] + 2 * d) * dxr[1] * df[0] + dxr[0] ** 2 * df[1]) / d
            )
        else:

            def bc_start0(diag, upper_diag, b):
                return diag, upper_diag, b

            def bc_start1(diag, upper_diag, b):
                diag = diag.at[0].set(1)
                upper_diag = upper_diag.at[0].set(0)
                b = b.at[0].set(bc_start[1])
                return diag, upper_diag, b

            def bc_start2(diag, upper_diag, b):
                diag = diag.at[0].set(2 * dx[0])
                upper_diag = upper_diag.at[0].set(dx[0])
                b = b.at[0].set(-0.5 * bc_start[1] * dx[0] ** 2 + 3 * (f[1] - f[0]))
                return diag, upper_diag, b

            diag, upper_diag, b = jax.lax.cond(
                bc_start[0] == 1, bc_start1, bc_start0, diag, upper_diag, b
            )
            diag, upper_diag, b = jax.lax.cond(
                bc_start[0] == 2, bc_start2, bc_start0, diag, upper_diag, b
            )

        if bc_end == "not-a-knot":
            d = x[-1] - x[-3]
            diag = diag.at[-1].set(dx[-2])
            lower_diag = lower_diag.at[-1].set(d)
            b = b.at[-1].set(
                (dxr[-1] ** 2 * df[-2] + (2 * d + dxr[-1]) * dxr[-2] * df[-1]) / d
            )
        else:

            def bc_end0(diag, lower_diag, b):
                return diag, lower_diag, b

            def bc_end1(diag, lower_diag, b):
                diag = diag.at[-1].set(1)
                lower_diag = lower_diag.at[-1].set(0)
                b = b.at[-1].set(bc_end[1])
                return diag, lower_diag, b

            def bc_end2(diag, lower_diag, b):
                diag = diag.at[-1].set(2 * dx[-1])
                lower_diag = lower_diag.at[-1].set(dx[-1])
                b = b.at[-1].set(0.5 * bc_end[1] * dx[-1] ** 2 + 3 * (f[-1] - f[-2]))
                return diag, lower_diag, b

            diag, lower_diag, b = jax.lax.cond(
                bc_end[0] == 1, bc_end1, bc_end0, diag, lower_diag, b
            )
            diag, lower_diag, b = jax.lax.cond(
                bc_end[0] == 2, bc_end2, bc_end0, diag, lower_diag, b
            )

        # this is needed to avoid singular matrix when there are duplicate x coords
        mask = diag == 0
        diag = jnp.where(mask, 1, diag)
        lower_diag = jnp.where(mask[1:], 0, lower_diag)
        upper_diag = jnp.where(mask[:-1], 0, upper_diag)
        b = jnp.where(mask, 0, b.T).T

        # see https://github.com/patrick-kidger/lineax/issues/148
        dtype = jnp.result_type(diag, lower_diag, upper_diag, b)
        diag = diag.astype(dtype)
        lower_diag = lower_diag.astype(dtype)
        upper_diag = upper_diag.astype(dtype)
        b = b.astype(dtype)

        A = lx.TridiagonalLinearOperator(diag, lower_diag, upper_diag)

        solve = lambda b: lx.linear_solve(A, b, lx.Tridiagonal()).value
        fx = jnp.vectorize(solve, signature="(n)->(n)")(b.T).T
        fx = jnp.moveaxis(fx, 0, axis)
    return fx.astype(f.dtype)


@eqx.filter_jit
def _cardinal(x: jax.Array, f: jax.Array, axis: int, c: float = 0.0):
    dx = x[2:] - x[:-2]
    df = jnp.take(f, jnp.arange(2, f.shape[axis]), axis, mode="wrap") - jnp.take(
        f, jnp.arange(0, f.shape[axis] - 2), axis, mode="wrap"
    )
    dxi = jnp.where(dx == 0, 0, 1 / dx)
    if df.ndim > dxi.ndim:
        dxi = jnp.expand_dims(dxi, tuple(range(1, df.ndim)))
        dxi = jnp.moveaxis(dxi, 0, axis)
    df = dxi * df
    fx0 = jnp.take(f, jnp.array([1]), axis, mode="wrap") - jnp.take(
        f, jnp.array([0]), axis, mode="wrap"
    )
    fx0 *= jnp.where(x[0] == x[1], 0, 1 / (x[1] - x[0]))
    fx1 = jnp.take(f, jnp.array([-1]), axis, mode="wrap") - jnp.take(
        f, jnp.array([-2]), axis, mode="wrap"
    )
    fx1 *= jnp.where(x[-1] == x[-2], 0, 1 / (x[-1] - x[-2]))

    fx = (1 - c) * jnp.concatenate([fx0, df, fx1], axis=axis)
    return fx


@eqx.filter_jit
def _monotonic(x: jax.Array, f: jax.Array, axis: int, zero_slope: bool):
    f = jnp.moveaxis(f, axis, 0)
    fshp = f.shape
    if f.ndim == 1:
        # So that _edge_case doesn't end up assigning to scalars
        x = x[:, None]
        f = f[:, None]
    hk = x[1:] - x[:-1]
    df = jnp.diff(f, axis=0)
    hki = jnp.where(hk == 0, 0, 1 / hk)
    if df.ndim > hki.ndim:
        hki = jnp.expand_dims(hki, tuple(range(1, df.ndim)))

    mk = hki * df

    smk = jnp.sign(mk)
    condition = (smk[1:, :] != smk[:-1, :]) | (mk[1:, :] == 0) | (mk[:-1, :] == 0)

    w1 = 2 * hk[1:] + hk[:-1]
    w2 = hk[1:] + 2 * hk[:-1]

    if df.ndim > w1.ndim:
        w1 = jnp.expand_dims(w1, tuple(range(1, df.ndim)))
        w2 = jnp.expand_dims(w2, tuple(range(1, df.ndim)))

    whmean = (w1 / mk[:-1, :] + w2 / mk[1:, :]) / (w1 + w2)

    dk = jnp.where(condition, 0, 1.0 / whmean)

    def slope_zero():
        d0 = jnp.zeros((1, dk.shape[1]), dtype=f.dtype)
        d1 = jnp.zeros((1, dk.shape[1]), dtype=f.dtype)
        return d0, d1

    def slope_nonzero():
        # special case endpoints, as suggested in
        # Cleve Moler, Numerical Computing with MATLAB, Chap 3.6 (pchiptx.m)
        def _edge_case(h0: jax.Array, h1: jax.Array, m0: jax.Array, m1: jax.Array):
            # one-sided three-point estimate for the derivative
            d = ((2 * h0 + h1) * m0 - h0 * m1) / (h0 + h1)

            # try to preserve shape
            mask = jnp.sign(d) != jnp.sign(m0)
            mask2 = (jnp.sign(m0) != jnp.sign(m1)) & (jnp.abs(d) > 3.0 * jnp.abs(m0))
            mmm = (~mask) & mask2

            d = jnp.where(mask, 0.0, d)
            d = jnp.where(mmm, 3.0 * m0, d)
            return d

        hk = 1 / hki
        d0 = _edge_case(hk[0, :], hk[1, :], mk[0, :], mk[1, :])[None]
        d1 = _edge_case(hk[-1, :], hk[-2, :], mk[-1, :], mk[-2, :])[None]
        return d0, d1

    d0, d1 = jax.lax.cond(zero_slope, slope_zero, slope_nonzero)

    dk = jnp.concatenate([d0, dk, d1])
    dk = dk.reshape(fshp)
    return jnp.moveaxis(dk, 0, axis)


@eqx.filter_jit
def _akima(x, f, axis):
    # Original implementation in MATLAB by N. Shamsundar (BSD licensed), see
    # https://www.mathworks.com/matlabcentral/fileexchange/1814-akima-interpolation
    dx = jnp.diff(x)
    f = jnp.moveaxis(f, axis, 0)
    # determine slopes between breakpoints
    m = jnp.empty((x.size + 3,) + f.shape[1:], dtype=f.dtype)
    dx = dx[(slice(None),) + (None,) * (f.ndim - 1)]
    mask = dx == 0
    dx = jnp.where(mask, 1, dx)
    dxi = jnp.where(mask, 0.0, 1 / dx)
    m = m.at[2:-2].set(jnp.diff(f, axis=0) * dxi)

    # add two additional points on the left ...
    m = m.at[1].set(2.0 * m[2] - m[3])
    m = m.at[0].set(2.0 * m[1] - m[2])
    # ... and on the right
    m = m.at[-2].set(2.0 * m[-3] - m[-4])
    m = m.at[-1].set(2.0 * m[-2] - m[-3])

    # df = derivative of f at x
    # df = (|m4 - m3| * m2 + |m2 - m1| * m3) / (|m4 - m3| + |m2 - m1|)
    # if m1 == m2 != m3 == m4, the slope at the breakpoint is not
    # defined. Use instead 1/2(m2 + m3)
    dm = jnp.abs(jnp.diff(m, axis=0))
    m2 = m[1:-2]
    m3 = m[2:-1]
    m4m3 = dm[2:]  # |m4 - m3|
    m2m1 = dm[:-2]  # |m2 - m1|
    f12 = m4m3 + m2m1
    mask = f12 > 1e-9 * jnp.max(f12, initial=-jnp.inf)
    df = (m4m3 * m2 + m2m1 * m3) / jnp.where(mask, f12, 1.0)
    df = jnp.where(mask, df, 0.5 * (m[3:] + m[:-3]))
    return jnp.moveaxis(df, 0, axis)
