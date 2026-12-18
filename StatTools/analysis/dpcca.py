import gc
import warnings
from collections.abc import Iterable
from contextlib import closing
from ctypes import c_double
from functools import partial
from multiprocessing import Pool
from typing import Union

import numpy as np

from .dfa import _detrend_segment


def _get_xp(backend: str):
    if backend not in ("cpu", "cuda"):
        raise ValueError("backend must be 'cpu' or 'cuda'")

    if backend == "cpu":
        return np

    try:
        import cupy as cp
    except ImportError:
        warnings.warn(
            "CuPy could not be imported; falling back to the CPU backend.",
            UserWarning,
            stacklevel=3,
        )
        return np

    return cp


def _covariation_single_signal(signal: np.ndarray, xp=np):
    """
    Implementation equation (4) from [1]
    [1] Yuan, N., Fu, Z., Zhang, H. et al. Detrended Partial-Cross-Correlation Analysis: A New Method for Analyzing Correlations in Complex System. Sci Rep 5, 8143 (2015). https://doi.org/10.1038/srep08143
    """
    F = xp.zeros((signal.shape[0], signal.shape[0]), dtype=float)
    for n in range(signal.shape[0]):
        for m in range(n + 1):
            F[n][m] = xp.mean(signal[n] * signal[m])
            F[m][n] = F[n][m]
    return F


def _covariation(signal_1: np.ndarray, signal_2: np.ndarray = None, xp=np):
    """
    Implementation equation (4) from [1]
    [1] Yuan, N., Fu, Z., Zhang, H. et al. Detrended Partial-Cross-Correlation Analysis: A New Method for Analyzing Correlations in Complex System. Sci Rep 5, 8143 (2015). https://doi.org/10.1038/srep08143
    """
    if signal_2 is None:
        return _covariation_single_signal(signal_1, xp)

    F = xp.zeros((signal_1.shape[0], signal_1.shape[0]), dtype=float)
    for n in range(signal_1.shape[0]):
        for m in range(signal_2.shape[0]):
            F[n][m] = xp.mean(signal_1[n] * signal_2[m])
    return F


def _correlation(F: np.ndarray, xp=np):
    """
    Implementation equation (6) from [1]
    [1] Yuan, N., Fu, Z., Zhang, H. et al. Detrended Partial-Cross-Correlation Analysis: A New Method for Analyzing Correlations in Complex System. Sci Rep 5, 8143 (2015). https://doi.org/10.1038/srep08143
    """
    R = xp.zeros((F.shape[0], F.shape[0]), dtype=float)
    for n in range(F.shape[0]):
        for m in range(n + 1):
            R[n][m] = F[n][m] / xp.sqrt(F[n][n] * F[m][m])
            R[m][n] = R[n][m]
    return R


def _cross_correlation(R: np.ndarray, xp=np):
    """
    Implementation equation (9) from [1]
    [1] Yuan, N., Fu, Z., Zhang, H. et al. Detrended Partial-Cross-Correlation Analysis: A New Method for Analyzing Correlations in Complex System. Sci Rep 5, 8143 (2015). https://doi.org/10.1038/srep08143
    """
    P = xp.zeros((R.shape[0], R.shape[0]), dtype=float)
    Cinv = xp.linalg.pinv(R, rcond=1e-10)
    for n in range(R.shape[0]):
        for m in range(n + 1):
            if Cinv[n][n] * Cinv[m][m] < 0:
                print(f" Error: Sqrt(-1)! No P array values for this S!")
                break
            P[n][m] = -Cinv[n][m] / xp.sqrt(Cinv[n][n] * Cinv[m][m])
            P[m][n] = P[n][m]
        else:
            continue
        break
    return P


# @profile()
def dpcca_worker(
    s: Union[int, Iterable],
    arr: Union[np.ndarray, None],
    step: float,
    pd: int,
    gc_params: tuple = None,
    short_vectors=False,
    n_integral=1,
    xp=np,
) -> Union[tuple, None]:
    """
    Core of DPCCA algorithm. Takes bunch of S-values and returns 3 3d-matrices,
    where [first index, second index, third index], where [S value, value of signal 1, value of signal 2].

    Args:
        s (Union[int, Iterable]): points where fluctuation function F(s) is calculated.
        arr (ndarray): dataset array.
        step (float): share of S - value.
        pd (np.int32): polynomial degree.
        gc_params (tuple, optional): _description_. Defaults to None.
        short_vectors (bool, optional): _description_. Defaults to False.
        n_integral (int, optional): Number of cumsum operation before computation. Defaults to 1.
    """
    gc.set_threshold(10, 2, 2)
    s_current = [s] if not isinstance(s, Iterable) else s

    cumsum_arr = arr
    for _ in range(n_integral):
        cumsum_arr = xp.cumsum(cumsum_arr, axis=1)

    shape = arr.shape
    F = xp.zeros((len(s_current), shape[0], shape[0]), dtype=float)
    R = xp.zeros((len(s_current), shape[0], shape[0]), dtype=float)
    P = xp.zeros((len(s_current), shape[0], shape[0]), dtype=float)

    for s_i, s_val in enumerate(s_current):
        if xp is not np:
            # Create sliding windows
            windows = xp.lib.stride_tricks.sliding_window_view(
                cumsum_arr, s_val, axis=1
            )
            windows = windows[:, :: int(step * s_val)]
            count = windows.shape[1]

            # Residual budget: 256 MiB
            batch = max(1, (256 * 1024**2) // (8 * shape[0] * int(s_val)))

            for start in range(0, count, batch):
                # Select window batch
                block = windows[:, start : start + batch]
                # Allocate residuals
                Y = xp.empty((shape[0], block.shape[1] * s_val), dtype=float)
                for n in range(shape[0]):
                    # Remove polynomial trend
                    residuals = _detrend_segment(block[n].T, pd, xp)
                    Y[n].reshape(block.shape[1], s_val)[:] = residuals.T
                    del residuals
                    if gc_params is not None and n % gc_params[0] == 0:
                        gc.collect(gc_params[1])

                # Accumulate weighted covariance
                F[s_i] += _covariation(Y, xp=xp) * block.shape[1]
                del Y

            # Average over windows
            F[s_i] /= count
        else:
            Y = []

            signal_view = xp.lib.stride_tricks.sliding_window_view(
                cumsum_arr, s_val, axis=1
            )
            signal_view = signal_view[:, :: int(step * s_val)]

            for n in range(cumsum_arr.shape[0]):
                W = signal_view[n].T
                if W.size == 0:
                    print(f"\tFor s = {s_val} W is an empty slice!")
                    if xp is not np:
                        P = xp.asnumpy(P)
                        R = xp.asnumpy(R)
                        F = xp.asnumpy(F)
                    return P, R, F

                residuals = _detrend_segment(W, pd, xp)
                Y.append((-residuals).T.reshape(-1))

                if gc_params is not None:
                    if n % gc_params[0] == 0:
                        gc.collect(gc_params[1])

            Y = xp.stack(Y)

            F[s_i] = _covariation(Y, xp=xp)
        R[s_i] = _correlation(F[s_i], xp=xp)
        P[s_i] = _cross_correlation(R[s_i], xp=xp)

    if xp is not np:
        P = xp.asnumpy(P)
        R = xp.asnumpy(R)
        F = xp.asnumpy(F)

    return P, R, F


def tds_dpcca_worker(
    s: Union[int, Iterable],
    arr: np.ndarray,
    step: float,
    pd: int,
    time_delays: Union[int, Iterable] = None,
    max_time_delay: int = None,
    gc_params: tuple = None,
    n_integral: int = 1,
    backend: str = "cpu",
) -> Union[tuple, None]:
    """
    Core of DPCAA algorithm with time lags. Takes bunch of S-values and returns 3 4d-matrices: first index
    represents length of time lags array. There is global data and indices: data in all input array and
    local data: data and indices in current window. Comparison signal_1 and signal_2 with time delays by indicies:
    find correlation and etc of x[i] and y[i+tau] and x[i] and y[i-tau] where tau is value of time lag.

    Args:
        s (Union[int, Iterable]): points where fluctuation function F(s) is calculated.
        arr (ndarray): dataset array.
        step (float): share of S - value.
        pd (np.int32): polynomial degree.
        time_delays (Union [int, Iterable]): array with time lags.
        max_time_delay (int): value of max time lag.
        gc_params (tuple, optional): _description_. Defaults to None.
        n_integral (int, optional): Number of cumsum operation before computation. Defaults to 1.

    Raises:
        ValueError: Time window couldnt be larger then input data array.
        ValueError: Use lags.

    Returns:
        tuple[np.ndarray, np.ndarray, np.ndarray]: [P, R, F], where
        [P,R,F] is 4d-matrices, where [lag value, S value, signal 1, signal 2], where
        p is a partial cross-correlation levels on different time scales, coefficients can be used
        to characterize the `intrinsic` relations between the two time series, where one time series is ahead of the other
        on time scales of S.
        r is a coefficients matrix represents the level of cross-correlation on time scales of S.
        However, it should be noted that it only shows the relations between two time series, where one time series
        is ahead of the other.
        This may provide spurious correlation information if the two time series are both correlated with other signals.
        f is a covariance matrix (covariance between any two residuals on each scale).
    """
    xp = _get_xp(backend)
    arr = xp.asarray(arr)

    if max_time_delay is None:
        return dpcca_worker(s, arr, step, pd, gc_params, n_integral=n_integral, xp=xp)

    s_list = [s] if isinstance(s, int) else list(s)

    if time_delays is not None:
        time_delay_list = np.arange(-time_delays, time_delays + 1, dtype=int)
    elif max_time_delay is not None:
        time_delay_list = np.arange(-max_time_delay, max_time_delay + 1, dtype=int)
    else:
        raise ValueError("Use lags")

    n_lags = len(time_delay_list)  # length of input time lags array
    n_signals, n = arr.shape
    cumsum_arr = arr
    for _ in range(n_integral):
        cumsum_arr = xp.cumsum(cumsum_arr, axis=1)  # integral sum

    f = xp.zeros(
        (n_lags, len(s_list), n_signals, n_signals), dtype=xp.float64
    )  # covariation
    r = xp.zeros(
        (n_lags, len(s_list), n_signals, n_signals), dtype=xp.float64
    )  # levels of cross correlation
    p = xp.zeros(
        (n_lags, len(s_list), n_signals, n_signals), dtype=xp.float64
    )  # partial cross correlation levels

    for s_i, s_val in enumerate(s_list):
        if s_val > n:
            raise ValueError("Time window couldnt be larger then input data array")
        start = np.arange(
            0, n - s_val + 1
        )  # all indices of beginning of the windows in input data array
        start_window = start[
            :: int(step * s_val)
        ]  # biginning of the all windows with step
        n_windows = len(start_window)  # value of windows

        signal_view = xp.lib.stride_tricks.sliding_window_view(
            cumsum_arr, window_shape=s_val, axis=1
        )  # sliding window
        signal_view = signal_view[
            :, :: int(step * s_val), :
        ]  # (signals,all windows, len of window)

        # We have global data and indices: data in all input array
        # local data: data and indices in current window
        # compare signal_1 and signal_2 with time delays by indices: find correlation and etc of
        # x[i] and y[i+tau] and x[i] and y[i-tau] where tau is value of time lag. Also we have limits:
        # if time lag>0: global start index-value of start position of current window, global_end: min(start_pos+s_val,n-lag)
        # where s_val is length of current window also index of current value must be less then (n-lag) where n is length of input array
        # local end index must be less then (length of current window-time lag). Cross points is value of points for analyse.
        # if time lag<0: global start: max(value of start position of current window, value of start position of current window-time lag)
        # global end is value of start position of current window+ length of current window.
        # Also we have shift_sig: index of current value in current time window of signal without lag: x[i] and x[i+tau]
        # and shift_sig_lag: index of current value in current time window of signal with lag
        # index of current value in current time window of signal with lag: x[i-tau] and x[i].
        for lag_index, lag in enumerate(time_delay_list):
            for w in range(n_windows):
                start_pos = start_window[w]
                if lag >= 0:  # value of start position of current window
                    global_end = min(start_pos + s_val, n - lag)
                    if (
                        start_pos >= global_end
                    ):  # start position cant be larger then global index lag
                        continue
                    local_end = s_val - lag
                    if local_end <= 0:
                        continue

                    cross_points = min(global_end - start_pos, local_end)
                    if cross_points <= 0:
                        continue

                    shift_sig = 0
                    shift_sig_lag = lag
                else:
                    global_start = max(start_pos, start_pos - lag)
                    global_end = start_pos + s_val

                    if global_start >= global_end:
                        continue

                    cross_points = global_end - global_start
                    if cross_points <= 0:
                        continue

                    shift_sig = -lag
                    shift_sig_lag = 0

                data_true = signal_view[:, w, shift_sig : shift_sig + cross_points]
                data_lag_true = signal_view[
                    :, w, shift_sig_lag : shift_sig_lag + cross_points
                ]
                signal_windows = _detrend_segment(data_true.T, pd, xp).T
                signal_lag_windows = _detrend_segment(data_lag_true.T, pd, xp).T

                covariation = _covariation(signal_windows, signal_lag_windows, xp)
                correlation = _correlation(covariation, xp)
                cross_correlation = _cross_correlation(correlation, xp)

            f[lag_index, s_i] = covariation
            r[lag_index, s_i] = correlation
            p[lag_index, s_i] = cross_correlation

    if xp is not np:
        p = xp.asnumpy(p)
        r = xp.asnumpy(r)
        f = xp.asnumpy(f)

    return p, r, f


def concatenate_3d_matrices(p: np.ndarray, r: np.ndarray, f: np.ndarray):
    P = np.concatenate(p, axis=1)[0]
    R = np.concatenate(r, axis=1)[0]
    F = np.concatenate(f, axis=1)[0]

    return P, R, F


def dpcca(
    arr: np.ndarray,
    pd: int,
    step: float,
    s: Union[int, Iterable],
    max_lag=None,
    buffer=None,
    gc_params: tuple = None,
    short_vectors: bool = False,
    n_integral: int = 1,
    processes: int = 1,
    backend: str = "cpu",
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Implementation of the Detrended Partial-Cross-Correlation Analysis method proposed by Yuan, N. et al.[1]

    Basic usage:
    You can get whole F(s) function for first vector as:
    ```python
    s_vals = [i**2 for i in range(1, 5)]
    P, R, F, S = dpcaa(input_array, 2, 0.5, s_vals, len(s_vals))
    fluct_func = [F[s][0][0] for s in s_vals]
    ```
    [1] Yuan, N., Fu, Z., Zhang, H. et al. Detrended Partial-Cross-Correlation Analysis:
    A New Method for Analyzing Correlations in Complex System. Sci Rep 5, 8143 (2015).
    https://doi.org/10.1038/srep08143

    Args:
        arr (ndarray): dataset array
        pd (int): polynomial degree
        step (float): share of S - value. It's set usually as 0.5. The integer part of the number will be taken
        s (Union[int, Iterable]): points where fluctuation function F(s) is calculated. More on that in the article.
        max_lag (int, optional): value of max time lag. Defaults to None.
        processes (int, optional): num of workers to spawn. Defaults to 1.
        buffer (Union[bool, SharedBuffer], optional): Deprecated. Do not considered. Defaults to False.
        gc_params (tuple, optional): _description_. Defaults to None.
        short_vectors (bool, optional): _description_. Defaults to False.
        n_integral (int, optional): Number of cumsum operation before computation. Defaults to 1.

    Raises:
        ValueError: No valid scales below the series length remain.
        ValueError: With max_lag, scales must not exceed L / 4.

    Returns:
        tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]: [P, R, F^2, S], where
        P is a partial cross-correlation levels on different time scales, coefficients can be used
        to characterize the `intrinsic` relations between the two time series on time scales of S.
        R is a coefficients matrix represents the level of cross-correlation on time scales of S.
        However, it should be noted that it only shows the relations between two time series.
        This may provide spurious correlation information if the two time series are both correlated with other signals.
        F^2 is a covariance matrix (covariance between any two residuals on each scale),
        S is used scales.
    """
    if buffer is not None:
        warnings.warn(
            message="Parameter buffer is deprecated",
            category=DeprecationWarning,
            stacklevel=2,
        )

    xp = _get_xp(backend)
    arr = xp.asarray(arr)

    if xp is not np and processes > 1:
        warnings.warn(
            "processes is ignored by the CUDA backend; using one GPU process.",
            UserWarning,
            stacklevel=2,
        )
        processes = 1

    if max_lag is not None:
        concatenate_all = False  # concatenate if 1d array , no need to use 3d P, R, F
        if arr.ndim == 1:
            arr = xp.array([arr])
            concatenate_all = True

        if isinstance(s, Iterable):
            init_s_len = len(s)
            s = list(filter(lambda x: x <= arr.shape[1] / 4, s))
            if len(s) < 1:
                raise ValueError(
                    "All input S values are larger than vector shape / 4 !"
                )
            if len(s) != init_s_len:
                print(f"\tDPCAA warning: only following S values are in use: {s}")
        elif isinstance(s, (float, int)):
            if s > arr.shape[1] / 4:
                raise ValueError("Cannot use S > L / 4")
            s = (s,)

        if (processes == 1 or len(s) == 1) and max_lag is not None:
            p, r, f = tds_dpcca_worker(
                s,
                arr,
                step,
                pd,
                time_delays=None,
                max_time_delay=max_lag,
                gc_params=gc_params,
                n_integral=n_integral,
                backend="cpu" if xp is np else "cuda",
            )

            if concatenate_all:
                return concatenate_3d_matrices(p, r, f) + (s,)
            else:
                return p, r, f, s

    if short_vectors:
        return dpcca_worker(
            s,
            arr,
            step,
            pd,
            gc_params=gc_params,
            short_vectors=True,
            n_integral=n_integral,
            xp=xp,
        ) + (s,)

    concatenate_all = False  # concatenate if 1d array , no need to use 3d P, R, F
    if arr.ndim == 1:
        arr = xp.array([arr])
        concatenate_all = True

    if isinstance(s, Iterable):
        s = list(s)

        if len(s) < 1:
            raise ValueError("No input S values were provided!")

        init_s = list(s)
        s = [x for x in s if x < arr.shape[1]]

        if len(s) < 1:
            raise ValueError(
                f"All input S values exceed or equal vector length L={arr.shape[1]}!"
            )
        if len(s) != len(init_s):
            print(
                f"\tDPCCA warning: some S values exceed vector length "
                f"L = {arr.shape[1]} and will be ignored. Used S: {s}"
            )

        if any(x > arr.shape[1] / 4 for x in s):
            print(
                f"\tDPCCA warning: some S values exceed the recommended limit "
                f"L / 4 = {arr.shape[1] / 4:.3f} and will still be used: {s}"
            )

    elif isinstance(s, (float, int)):
        if s >= arr.shape[1]:
            raise ValueError(f"Cannot use S >= L. Got S={s}, L={arr.shape[1]}")
        if s > arr.shape[1] / 4:
            print(
                f"\tDPCCA warning: S={s} exceeds the recommended limit "
                f"L / 4 = {arr.shape[1] / 4:.3f} and will still be used"
            )
        s = (s,)

    if processes == 1 or len(s) == 1:
        p, r, f = dpcca_worker(
            s,
            arr,
            step,
            pd,
            gc_params=gc_params,
            n_integral=n_integral,
            xp=xp,
        )
        if concatenate_all:
            return concatenate_3d_matrices(p, r, f) + (s,)
        return p, r, f, s

    processes = len(s) if processes > len(s) else processes

    S = np.array(s, dtype=int) if not isinstance(s, np.ndarray) else s
    S_by_workers = np.array_split(S, processes)

    with closing(Pool(processes=processes)) as pool:
        pool_result = pool.map(
            partial(
                dpcca_worker,
                arr=arr,
                step=step,
                pd=pd,
                gc_params=gc_params,
                n_integral=n_integral,
            ),
            S_by_workers,
        )

    P, R, F = np.array([]), np.array([]), np.array([])
    for res in pool_result:
        P = res[0] if P.size < 1 else np.vstack((P, res[0]))
        R = res[1] if R.size < 1 else np.vstack((R, res[1]))
        F = res[2] if F.size < 1 else np.vstack((F, res[2]))

    if concatenate_all:
        return concatenate_3d_matrices(P, R, F) + (s,)

    return P, R, F, s
