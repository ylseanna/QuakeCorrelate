from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Tuple, Dict

import numpy as np
from matplotlib.pyplot import figure
from pyproj.transformer import Transformer

import quakecorrelate as qc

from ..util import get_chunks_to_process

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from .classes import CorrelationFileMetadata


def calculate_distances(metadata: CorrelationFileMetadata):
    transformer = Transformer.from_crs("EPSG:4979", "EPSG:4978")

    index_mapper = {val: key for key, val in metadata.events.items()}

    # prep catalog with geocentric coords

    geocentric_catalog = {}

    for event_id, event in metadata.catalog.items():

        event_index = index_mapper[event_id]

        coords = transformer.transform(
            event["origin"]["lat"], event["origin"]["lon"], -event["origin"]["depth"]
        )

        geocentric_catalog[event_index] = {
            "X": coords[0],
            "Y": coords[1],
            "Z": coords[2],
        }

    # calculate distances

    distance_matrix = np.empty((len(metadata.events), len(metadata.events)))

    distance_matrix[:] = np.nan

    for primary_event_index, primary_coords in geocentric_catalog.items():
        primary_event_index = int(primary_event_index)

        # print("PRIMARY", primary_event_index)

        for secondary_event_index in range(
            primary_event_index
        ):  # up to but excluding primary
            secondary_coords = geocentric_catalog[str(secondary_event_index)]

            dist = np.sqrt(
                (primary_coords["X"] - secondary_coords["X"])
                * (primary_coords["X"] - secondary_coords["X"])
                + (primary_coords["Y"] - secondary_coords["Y"])
                * (primary_coords["Y"] - secondary_coords["Y"])
                + (primary_coords["Z"] - secondary_coords["Z"])
                * (primary_coords["Z"] - secondary_coords["Z"])
            )

            distance_matrix[primary_event_index, secondary_event_index] = dist

    return distance_matrix


def find_cross_channel_maximum_cross_correlation_value(
    correlation_file, maximum_matrix
):
    logger.info(f"Calculating maximum matrix...")

    # retrieve metadata from file
    event_indices = [int(index) for index in correlation_file.metadata.events.keys()]

    # start assigning chunks for processing
    ### NOTE: also necessary for serial processing as not working chunkwise is significantly slower due to continual de-compression of chunk files

    max_event_index = event_indices[-1]

    chunks_to_process = get_chunks_to_process(max_event_index, 2000)

    # find maxima

    # maximum_matrix = np.empty(
    #     (len(correlation_file.metadata.events), len(correlation_file.metadata.events))
    # )

    # maximum_matrix[:] = np.nan

    for primary_event_slice, secondary_event_slice in chunks_to_process:
        logger.info(
            f"--- Calculating maximum matrix for {primary_event_slice}, {secondary_event_slice}..."
        )

        # get values in chunk
        corr_values_array, lag_values_array, station_channel_index = (
            correlation_file._get_chunked_event_pair_corr_and_lag_values(
                primary_event_slice,
                secondary_event_slice,
            )
        )

        max_array = np.nanmax(corr_values_array, axis=2)

        print(max_array.shape)
        print(max_array)

        maximum_matrix[
            primary_event_slice[0] : primary_event_slice[1] + 1,
            secondary_event_slice[0] : secondary_event_slice[1] + 1,
        ] = max_array

    return maximum_matrix


class IDmapper:
    """Small utility class for mapping the array indices to string values for Station, Channel and Event IDs.

    Will usually have the index as the key for the primary dict, hence it can be indexed using ints, as it will convert to floats automatically
    """

    def __init__(self, mapping_dict: dict):
        self.dict: Dict = mapping_dict
        """The internal Dict with the key-value mappings, typically keyed with the 'integer' index, with values as the Station, Channel or Event IDs."""

    def __repr__(self):
        return f"ID mapper instance with {len(self.dict)} key-value pairs"

    def __str__(self):
        if self.dict:
            return f"ID mapper instances\n:{self.dict}"
        else:
            return "Empty ID mapper instance"

    def __iter__(self):
        for station_name in self.dict.keys():
            yield station_name

    def __len__(self):
        return len(self.dict)

    @property
    def inverted(self) -> Dict:
        """A safely inverted version of the internal Dict. Hence with value-key mapping, and hence typically maps the Station, Channel and Event IDs to the 'integer' indices."""
        return {
            str(val): check_if_can_be_int_or_float(key)
            for key, val in self.dict.items()
        }

    def get(self, key):
        """Exposes the internal Dict's :code:`get()` method."""
        return self[key]

    def __getitem__(self, key):
        return self.dict[str(key)]

    def values(self):
        """Exposes the internal Dict's :code:`values()` method."""
        return self.dict.values()

    def items(self):
        """Exposes the internal Dict's :code:`items()` method."""
        return self.dict.items()

    def keys(self):
        """Exposes the internal Dict's :code:`keys()` method."""
        return self.dict.keys()


def check_if_can_be_int_or_float(s):
    try:
        f = float(s)
        i = int(f)
        return i if i == f else f
    except ValueError:
        return str(s)
