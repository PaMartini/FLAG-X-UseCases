"""Fit landmark-based mappings compatible with cytonormpy's spline interface."""

import warnings

import numpy as np
from KDEpy import FFTKDE
from cytonormpy._normalization._spline_calc import Splines
from detecta import detect_peaks
from skfda.preprocessing.registration import landmark_elastic_registration_warping
from skfda.representation.grid import FDataGrid
from sklearn.cluster import KMeans


class FDAMapping:
    """A fitted mapping, with linear extrapolation beyond its FDA grid."""

    def __init__(self, batch, cluster, channel, grid=None, values=None):
        self.batch = batch
        self.cluster = cluster
        self.channel = channel
        self.grid = grid
        self.values = values

    def is_fit(self):
        return True

    def transform(self, data):
        data = np.asarray(data, dtype=float)
        if not np.isfinite(data).all():
            raise ValueError("FDA mapping input contains non-finite values")
        if self.grid is None:
            return data.copy()
        result = np.interp(data, self.grid, self.values)
        left_slope = (self.values[1] - self.values[0]) / (self.grid[1] - self.grid[0])
        right_slope = (self.values[-1] - self.values[-2]) / (self.grid[-1] - self.grid[-2])
        result = np.where(data < self.grid[0],
                          self.values[0] + left_slope * (data - self.grid[0]), result)
        return np.where(data > self.grid[-1],
                        self.values[-1] + right_slope * (data - self.grid[-1]), result)


def _paired_landmarks(target_peaks, reference_peaks):
    """Pair peaks belonging to the same one-dimensional K-means cluster."""
    if not len(target_peaks) or not len(reference_peaks):
        return None
    peaks = np.concatenate((target_peaks, reference_peaks))
    origins = np.concatenate((np.zeros(len(target_peaks)), np.ones(len(reference_peaks))))
    model = KMeans(n_clusters=len(target_peaks), random_state=42, n_init=10)
    labels = model.fit_predict(peaks.reshape(-1, 1))
    pairs = []
    for cluster, center in enumerate(model.cluster_centers_.ravel()):
        members = labels == cluster
        target = peaks[members & (origins == 0)]
        reference = peaks[members & (origins == 1)]
        if target.size and reference.size:
            pairs.append((target[np.argmin(abs(target - center))],
                          reference[np.argmin(abs(reference - center))]))
    if not pairs:
        return None
    pairs = np.asarray(sorted(pairs))
    if np.any(np.diff(pairs[:, 0]) <= 0) or np.any(np.diff(pairs[:, 1]) <= 0):
        return None
    return pairs


def _fit_mapping(target, reference, batch, cluster, channel, peak_threshold, grid_size):
    identity = FDAMapping(batch, cluster, channel)
    if not target.size or not reference.size:
        return identity, "reference or target has no events"
    if not np.isfinite(target).all() or not np.isfinite(reference).all():
        raise ValueError(f"Non-finite reference data for batch {batch}, cluster {cluster}, channel {channel}")
    if target.size < 2 or reference.size < 2 or np.ptp(target) == 0 or np.ptp(reference) == 0:
        return identity, "reference or target has insufficient variation"

    low = min(target.min(), reference.min())
    high = max(target.max(), reference.max())
    padding = max((high - low) * 0.05, 0.1)
    grid = np.linspace(low - padding, high + padding, grid_size)
    target_pdf = FFTKDE(kernel="gaussian", bw="silverman").fit(target).evaluate(grid)
    reference_pdf = FFTKDE(kernel="gaussian", bw="silverman").fit(reference).evaluate(grid)
    target_peaks = grid[detect_peaks(target_pdf, mph=peak_threshold * target_pdf.max())]
    reference_peaks = grid[detect_peaks(reference_pdf, mph=peak_threshold * reference_pdf.max())]
    pairs = _paired_landmarks(target_peaks, reference_peaks)
    if pairs is None:
        return identity, "no ordered target/reference peak pairs could be matched"
    if len(pairs) < len(target_peaks) or len(pairs) < len(reference_peaks):
        warnings.warn(
            f"FDA mapping for batch {batch}, cluster {cluster}, channel {channel}: "
            f"matched {len(pairs)} of {len(target_peaks)} target and "
            f"{len(reference_peaks)} reference peaks",
            UserWarning,
            stacklevel=2,
        )

    # FDA maps registered coordinates to original coordinates. Treat the
    # reference as original so the resulting function maps target to reference.
    reference_function = FDataGrid([reference_pdf], grid_points=grid)
    warping = landmark_elastic_registration_warping(
        reference_function, landmarks=[pairs[:, 1]], location=pairs[:, 0]
    )
    values = np.asarray(warping.data_matrix).reshape(-1)
    if values.shape != grid.shape or not np.isfinite(values).all() or np.any(np.diff(values) < 0):
        raise ValueError(f"Invalid FDA mapping for batch {batch}, cluster {cluster}, channel {channel}")
    return FDAMapping(batch, cluster, channel, grid, values), None


def calculate_fda_splines(cn, goal, peak_threshold=0.001, grid_size=4096):
    """Fit mappings for every batch, cluster and channel to one reference batch.

    Call after cn.calculate_quantiles(). The goal batch is left unchanged.
    Missing or insufficiently variable populations receive an identity mapping
    with a warning. Non-finite data and other invalid inputs raise an error.
    """
    if isinstance(goal, bool) or not isinstance(goal, (int, np.integer)):
        raise ValueError("FDA normalization requires an integer reference batch goal")
    if goal not in cn.batches:
        raise ValueError(f"FDA reference batch {goal} not found; available batches: {cn.batches}")
    if not 0 <= peak_threshold <= 1:
        raise ValueError("peak_threshold must be between 0 and 1")
    if not isinstance(grid_size, int) or grid_size < 3:
        raise ValueError("grid_size must be an integer of at least 3")

    data = cn._datahandler.get_ref_data_df()
    batches = data.index.get_level_values("batch")
    clusters = data.index.get_level_values("clusters")
    splines = Splines(batches=cn.batches, clusters=cn.clusters, channels=cn.channels)
    for batch in cn.batches:
        for cluster in cn.clusters:
            target_rows = (batches == batch) & (clusters == cluster)
            reference_rows = (batches == goal) & (clusters == cluster)
            for channel in cn.channels:
                if batch == goal:
                    mapping, reason = FDAMapping(batch, cluster, channel), None
                elif cluster in cn._not_calculated[batch] or cluster in cn._not_calculated[goal]:
                    mapping = FDAMapping(batch, cluster, channel)
                    reason = "target or reference has fewer than the required quantile events"
                else:
                    target = data.loc[target_rows, channel].to_numpy(dtype=float)
                    reference = data.loc[reference_rows, channel].to_numpy(dtype=float)
                    mapping, reason = _fit_mapping(
                        target, reference, batch, cluster, channel, peak_threshold, grid_size
                    )
                if reason:
                    warnings.warn(
                        f"FDA mapping for batch {batch}, cluster {cluster}, channel {channel}: "
                        f"{reason}; leaving values unchanged",
                        UserWarning,
                        stacklevel=2,
                    )
                splines.add_spline(mapping)
    cn.splinefuncs = splines
