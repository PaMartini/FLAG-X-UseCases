"""Shared operations for spillover matrices and FCS metadata."""

import csv

import numpy as np


def spillover_values_match(first, other):
    """Compare matrix values by position, ignoring channel names."""
    if first is None or other is None:
        return first is None and other is None
    return first.shape == other.shape and np.allclose(first.to_numpy(), other.to_numpy())


def remap_spillover_channels(spill, original_names, output_names, delete_channels):
    """Rename spillover channels using the same positional mapping as channel preparation."""
    retained_names = [name for name in original_names if name not in (delete_channels or [])]
    if len(retained_names) != len(output_names):
        raise ValueError('Retained and output channel counts do not match')
    mapping = dict(zip(retained_names, output_names))
    return spill.rename(index=mapping, columns=mapping)


def serialize_spillover(spill):
    """Serialize a labeled spillover matrix for FCS metadata."""
    names = list(spill.columns)
    return ','.join(
        [str(len(names)), *names, *(str(value) for value in spill.to_numpy().ravel())]
    )


def write_spillover_comparison(path, reference, differences):
    """Write the reference and differing matrices to a comparison CSV."""
    with open(path, 'w', newline='', encoding='utf-8') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(['Comparison of spillover compensation matrices'])
        for filename, matrix in [reference, *differences]:
            writer.writerow([])
            writer.writerow([f'File: {filename}'])
            if matrix is None:
                writer.writerow(['no spillover matrix'])
            else:
                writer.writerow(['', *matrix.columns])
                for name, row in zip(matrix.index, matrix.to_numpy()):
                    writer.writerow([name, *row])
