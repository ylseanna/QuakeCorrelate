import logging
import time
from multiprocessing import Pool, set_start_method
from pathlib import Path
from shutil import copyfileobj, rmtree
from typing import Dict, List, Literal, Tuple, TypedDict

import zarr
from numpy import dtype, empty, isnan, nan, ndarray

from ..util import get_chunks_to_process
from .classes import CorrelationFileMetadata, StationGroup
from .dtcc import _write_dtcc_parallel, _write_single_event_pair_to_dtcc
from .util import (
    calculate_distances,
    find_cross_channel_maximum_cross_correlation_value,
)

logger = logging.getLogger(__name__)


class CorrelationFile:
    """Main interface for the correlation file written to during cross correlations.

    Args:
        filename: The filename of the .zarr file used to write correlations to, not used if *in_memory* is enabled
        in_memory: Description.
        overwrite_file: Whether or not to create a fresh correlation file, overwriting the existing one if needed.
        chunksize: The (squared) size of the chunks used for reading data arrays from the correlation file, determines the size of chunks when processing the correlations into a output format (e.g. dt.cc).
        shardsize: The (squared) size of the shards used for writing data arrays from the correlation file, determines the size of chunks processed during cross correlations.


    """

    def __init__(
        self,
        filename: str | Path = "./correlations.zarr",
        in_memory: bool = False,
        overwrite_file: bool = False,
        chunksize: int = 100,
        shardsize: int = 1000,
        horizontal_channels_postfix: Tuple[str] = ("E", "N", "1", "2"),
        vertical_channels_postfix: Tuple[str] = ("Z", "3"),
    ):
        # args
        self.filename: str = str(filename)
        """The filename of the .zarr file used to write correlations to"""
        self.chunksize: int = chunksize
        """The (squared) size of the chunks used for reading data arrays from the correlation file, determines the size of chunks when processing the correlations into a output format (e.g. dt.cc)"""
        self.shardsize: int = shardsize
        """The (squared) size of the shards used for writing data arrays from the correlation file, determines the size of chunks processed during cross correlations."""

        filename = Path(filename)

        if overwrite_file:
            root_args = dict(mode="w")
        else:
            root_args = dict()

        # open (or create) zarr file
        self.root = zarr.open_group(
            store=(
                filename if not in_memory else zarr.storage.MemoryStore()
            ),  # keep story in memory, suitable for small correlation batches used for internal processes
            **root_args,  # overwrite or else default
        )

        self.metadata: CorrelationFileMetadata = CorrelationFileMetadata(
            self.root.attrs
        )
        """Metadata object containing metadata for the cross correlation, including e.g. station IDs, channel IDs, the event catalog, and optional Event ID to indexed ID for dt.cc export."""

        self.stations: List[str] = [
            group_name
            for group_name, _ in self.root.members()
            if group_name != ".composite"
        ]
        """List of stations IDs listed and available in this group. Does not include unprocessed station IDs."""

        self.horizontal_channels_postfix: Tuple[str] = horizontal_channels_postfix
        """Tuple of strings representing the final character in a SEED compatible channel ID for automatically recognising the horizontal channel IDs, e.g. HHN, HHE, EH1."""

        self.vertical_channels_postfix: Tuple[str] = vertical_channels_postfix
        """Tuple of strings representing the final character in a SEED compatible channel ID for automatically recognising the vertical channel IDs, e.g. HHZ, EH3."""

    ### add indexing to CorrelationFile object - just refer straight to root

    def __getitem__(self, index):
        return StationGroup(self.root[index])

    ### iterate over station names
    def __iter__(self):
        for station in self.root:
            yield StationGroup(self.root[station])

    ### COMPOSITES

    def distances(self, force_calculation=False):
        if not ".composite" in self.root:
            composite_group = self.root.create_group(".composite")
        else:
            composite_group = self.root[".composite"]

        if not "distances" in composite_group:
            event_indices = [int(index) for index in self.metadata.events.keys()]

            max_event_index = event_indices[-1]

            distance_array = composite_group.create_array(
                f"distances",
                # data=lag_matrix.astype(np.dtype("float32")),
                shape=(max_event_index + 1, max_event_index + 1),
                dtype="float32",
                chunks=(self.chunksize, self.chunksize),
                shards=(self.shardsize, self.shardsize),
                fill_value=nan,
            )

            distances = calculate_distances(self.metadata)

            distance_array[:] = distances
        else:
            distance_array = composite_group["distances"]

            if force_calculation:
                distances = calculate_distances(self.metadata)

                distance_array[:] = distances

        return distance_array

    def corrmax(self, force_calculation=False):
        if not ".composite" in self.root:
            composite_group = self.root.create_group(".composite")
        else:
            composite_group = self.root[".composite"]

        if not "corrmax" in composite_group:
            event_indices = [int(index) for index in self.metadata.events.keys()]

            max_event_index = event_indices[-1]

            correlation_maximum_array = composite_group.create_array(
                f"corrmax",
                # data=lag_matrix.astype(np.dtype("float32")),
                shape=(max_event_index + 1, max_event_index + 1),
                dtype="float32",
                chunks=(self.chunksize, self.chunksize),
                shards=(self.shardsize, self.shardsize),
                fill_value=nan,
            )

            correlation_maximum = find_cross_channel_maximum_cross_correlation_value(
                self, correlation_maximum_array
            )

            # correlation_maximum_array[:] = correlation_maximum
        else:
            correlation_maximum_array = composite_group["corrmax"]

            if force_calculation:
                correlation_maximum = (
                    find_cross_channel_maximum_cross_correlation_value(
                        self, correlation_maximum_array
                    )
                )

                # correlation_maximum_array[:] = correlation_maximum

        return correlation_maximum_array

    ### WRITE

    def write_correlation_matrix(
        self,
        corr_matrix: ndarray,
        station: str,
        channel: str,
        primary_event_slice: Literal["all"] | Tuple[int, int] = "all",
        secondary_event_slice: Literal["all"] | Tuple[int, int] = "all",
    ):
        """Method for writing a correlation matrix to the correlation file.

        Automates generating the station and channel groups if they are not present, and can write partial arrays.

        Args:
            corr_matrix: Correlation matrix to be written, with uncalculated values as :code:`NaN` values.
            station: Station ID for which the correlation matrix is being written.
            channel: Channel ID for which the correlation matrix is being written.
            primary_event_slice: Slice of the correlation matrix that is being written on the primary axis (the 'A'-matrix), provided as a tuple with the first and the last index.
            secondary_event_slice: Slice of the correlation matrix that is being written on the secondary axis (the 'B'-matrix), provided as a tuple with the first and the last index.
        """
        # retrieve metadata from file
        events = self.metadata.events

        event_indices = [int(index) for index in events.keys()]

        max_event_index = event_indices[-1]

        # check if array exists (can probably be made more compact, but this helps readability)
        if station in self.root:
            if channel in self.root[station]:
                if "corr_values" in self.root[station][channel]:
                    array_exists = True
                else:
                    array_exists = False
            else:
                array_exists = False
        else:
            array_exists = False

        # create or access array
        if not array_exists:
            corr_array = self.root.create_array(
                f"{station}/{channel}/corr_values",
                # data=corr_matrix.astype(np.dtype("float32")),
                shape=(max_event_index + 1, max_event_index + 1),
                dtype="float32",
                chunks=(self.chunksize, self.chunksize),
                shards=(self.shardsize, self.shardsize),
                fill_value=nan,
            )
        else:
            corr_array = self.root[station][channel]["corr_values"]

        # write data
        if primary_event_slice == "all" and secondary_event_slice == "all":
            corr_array[:, :] = corr_matrix.astype(dtype("float32"))
        else:
            corr_array[
                primary_event_slice[0] : primary_event_slice[1] + 1,
                secondary_event_slice[0] : secondary_event_slice[1] + 1,
            ] = corr_matrix.astype(dtype("float32"))

    def write_lag_matrix(
        self,
        lag_matrix: ndarray,
        station: str,
        channel: str,
        primary_event_slice: Literal["all"] | Tuple[int, int] = "all",
        secondary_event_slice: Literal["all"] | Tuple[int, int] = "all",
    ):
        """Method for writing a lag matrix to the correlation file.

        Automates generating the station and channel groups if they are not present, and can write partial arrays.

        Args:
            corr_matrix: Lag matrix to be written, with uncalculated values as :code:`NaN` values.
            station: Station ID for which the lag matrix is being written.
            channel: Channel ID for which the lag matrix is being written.
            primary_event_slice: Slice of the lag matrix that is being written on the primary axis (the 'A'-matrix), provided as a tuple with the first and the last index.
            secondary_event_slice: Slice of the lag matrix that is being written on the secondary axis (the 'B'-matrix), provided as a tuple with the first and the last index.
        """

        # retrieve metadata from file
        events = self.metadata.events

        event_indices = [int(index) for index in events.keys()]

        max_event_index = event_indices[-1]

        # check if array exists (can probably be made more compact, but this helps readability)
        if station in self.root:
            if channel in self.root[station]:
                if "lag_values" in self.root[station][channel]:
                    array_exists = True
                else:
                    array_exists = False
            else:
                array_exists = False
        else:
            array_exists = False

        # create or access array
        if not array_exists:
            lag_array = self.root.create_array(
                f"{station}/{channel}/lag_values",
                # data=lag_matrix.astype(np.dtype("float32")),
                shape=(max_event_index + 1, max_event_index + 1),
                dtype="float32",
                chunks=(self.chunksize, self.chunksize),
                shards=(self.shardsize, self.shardsize),
                fill_value=nan,
            )
        else:
            lag_array = self.root[station][channel]["lag_values"]

        # write data
        if primary_event_slice == "all" and secondary_event_slice == "all":
            lag_array[:, :] = lag_matrix.astype(dtype("float32"))
        else:
            lag_array[
                primary_event_slice[0] : primary_event_slice[1] + 1,
                secondary_event_slice[0] : secondary_event_slice[1] + 1,
            ] = lag_matrix.astype(dtype("float32"))

    ### SLICE

    def _slice_traces_by_station_and_channel(
        self,
        primary_event_slice: Literal["all"] | Tuple[int, int] = "all",
        secondary_event_slice: Literal["all"] | Tuple[int, int] = "all",
        with_corr_file_index: bool = True,
    ) -> (
        Dict[str, Dict[str, List[int]]]
        | Dict[str, Dict[str, Tuple[List[int], List[int]]]]
    ):
        event_indices = [int(index) for index in self.metadata.events.keys()]

        stations = list(self.metadata.stations.values())

        channels = list(self.metadata.channels.values())

        slice_dict = {}

        if primary_event_slice == secondary_event_slice:

            event_indices_slice = (
                event_indices
                if primary_event_slice == "all"
                else event_indices[primary_event_slice[0] : primary_event_slice[1] + 1]
            )

            for event_index in event_indices_slice:
                event_id = self.metadata.events[str(event_index)]

                event_info = self.metadata["catalog"][event_id]

                for pick in event_info["picks"]:
                    if (
                        pick["station_name"] in stations
                        and pick["channel_name"] in channels
                    ):
                        if pick["station_name"] not in slice_dict:
                            slice_dict[pick["station_name"]] = dict()

                        if pick["channel_name"] not in slice_dict[pick["station_name"]]:
                            slice_dict[pick["station_name"]][
                                pick["channel_name"]
                            ] = list()

                        slice_dict[pick["station_name"]][pick["channel_name"]].append(
                            int(event_index)
                        )
        else:
            # assign which events to process, slice if necessary
            primary_event_indices = (
                event_indices
                if primary_event_slice == "all"
                else event_indices[primary_event_slice[0] : primary_event_slice[1] + 1]
            )

            secondary_event_indices = (
                event_indices
                if primary_event_slice == "all"
                else event_indices[
                    secondary_event_slice[0] : secondary_event_slice[1] + 1
                ]
            )

            for event_index in primary_event_indices:
                event_id = self.metadata.events[str(event_index)]

                event_info = self.metadata["catalog"][event_id]

                for pick in event_info["picks"]:
                    if (
                        pick["station_name"] in stations
                        and pick["channel_name"] in channels
                    ):
                        if pick["station_name"] not in slice_dict:
                            slice_dict[pick["station_name"]] = dict()

                        if pick["channel_name"] not in slice_dict[pick["station_name"]]:
                            slice_dict[pick["station_name"]][pick["channel_name"]] = (
                                list(),
                                list(),
                            )

                        slice_dict[pick["station_name"]][pick["channel_name"]][
                            0
                        ].append(int(event_index))

            for event_index in secondary_event_indices:
                event_id = self.metadata.events[str(event_index)]

                event_info = self.metadata["catalog"][event_id]

                for pick in event_info["picks"]:
                    if (
                        pick["station_name"] in stations
                        and pick["channel_name"] in channels
                    ):
                        if pick["station_name"] not in slice_dict:
                            slice_dict[pick["station_name"]] = dict()

                        if pick["channel_name"] not in slice_dict[pick["station_name"]]:
                            slice_dict[pick["station_name"]][pick["channel_name"]] = (
                                list(),
                                list(),
                            )

                        slice_dict[pick["station_name"]][pick["channel_name"]][
                            1
                        ].append(int(event_index))

        return slice_dict

    def _get_chunked_event_pair_corr_and_lag_values(
        self,
        primary_event_slice: Tuple[int, int],
        secondary_event_slice: Tuple[int, int],
        stations: Literal["all"] | List[str] = "all",
        channels: Literal["all", "all_horiz", "all_vert"] | List[str] = "all",
        horizontal_channels_postfix: Tuple[str] = ("E", "N", "1", "2"),
        vertical_channels_postfix: Tuple[str] = ("Z", "3"),
    ):
        # make empty initial array with indexes
        station_channel_index = []

        # dynamically get all available station names, or not
        if stations == "all":
            station_names = list(self.root.group_keys())
        else:
            station_names = stations

        for station_name in station_names:
            if station_name in self.root:
                # dynamically get all available channel names, or not
                if (
                    channels == "all"
                    or channels == "all_horiz"
                    or channels == "all_vert"
                ):
                    channel_names = []
                    for channel_name, group in self.root[station_name].groups():
                        if channels == "all_horiz" and not channel_name.endswith(
                            tuple(horizontal_channels_postfix)
                        ):
                            continue  # skip iteration if not horizontal channel code
                        elif channels == "all_vert" and not channel_name.endswith(
                            tuple(vertical_channels_postfix)
                        ):
                            continue  # skip iteration if not vertical channel code

                        channel_names.append(channel_name)
                else:
                    channel_names = channels

                for channel_name in channel_names:
                    if channel_name in self.root[station_name]:
                        station_channel_index.append((station_name, channel_name))
                    else:
                        logger.warning(
                            "channel %s is not available for station %s in this correlation file",
                            channel_name,
                            station_name,
                        )
            else:
                logger.warning(
                    "stations %s is not available in this correlation file",
                    station_name,
                )

        if primary_event_slice == "all":
            station, channel = station_channel_index[0]
            primary_event_slice = (
                0,
                self.root[station][channel]["corr_values"].shape[0] - 1,
            )

        if secondary_event_slice == "all":
            station, channel = station_channel_index[0]
            secondary_event_slice = (
                0,
                self.root[station][channel]["corr_values"].shape[1] - 1,
            )

        # get corr values
        corr_values_array = empty(
            (
                primary_event_slice[1] - primary_event_slice[0] + 1,
                secondary_event_slice[1] - secondary_event_slice[0] + 1,
                len(station_channel_index),
            )
        )

        for index, station_channel in enumerate(station_channel_index):
            station, channel = station_channel

            corr_values_array[:, :, index] = self.root[station][channel]["corr_values"][
                primary_event_slice[0] : primary_event_slice[1] + 1,
                secondary_event_slice[0] : secondary_event_slice[1] + 1,
            ]

        # get lag values
        lag_values_array = empty(
            (
                primary_event_slice[1] - primary_event_slice[0] + 1,
                secondary_event_slice[1] - secondary_event_slice[0] + 1,
                len(station_channel_index),
            )
        )

        for index, station_channel in enumerate(station_channel_index):
            station, channel = station_channel

            lag_values_array[:, :, index] = self.root[station][channel]["lag_values"][
                primary_event_slice[0] : primary_event_slice[1] + 1,
                secondary_event_slice[0] : secondary_event_slice[1] + 1,
            ]

        return corr_values_array, lag_values_array, station_channel_index

    def _get_single_event_pair_lag_values(
        self,
        event_index_a: int,
        event_index_b: int,
        stations: Literal["all"] | List[str] = "all",
        channels: Literal["all", "all_horiz", "all_vert"] | List[str] = "all",
        horizontal_channels_postfix: Tuple[str] = ("E", "N", "1", "2"),
        vertical_channels_postfix: Tuple[str] = ("Z", "3"),
    ) -> Dict[str, Dict[str, float]]:
        lag_values_dict = {}

        # dynamically get all available station names, or not
        if stations == "all":
            station_names = list(self.root.group_keys())
        else:
            station_names = stations

        for station_name in station_names:
            if station_name in self.root:
                lag_values_dict[station_name] = {}

                # dynamically get all available channel names, or not
                if (
                    channels == "all"
                    or channels == "all_horiz"
                    or channels == "all_vert"
                ):
                    channel_names = []
                    for channel_name, group in self.root[station_name].groups():
                        if channels == "all_horiz" and not channel_name.endswith(
                            tuple(horizontal_channels_postfix)
                        ):
                            continue  # skip iteration if not horizontal channel code
                        elif channels == "all_vert" and not channel_name.endswith(
                            tuple(vertical_channels_postfix)
                        ):
                            continue  # skip iteration if not vertical channel code

                        channel_names.append(channel_name)
                else:
                    channel_names = channels

                for channel_name in channel_names:
                    if channel_name in self.root[station_name]:
                        lag_value = self.root[station_name][channel_name]["lag_values"][
                            event_index_a, event_index_b
                        ]

                        if not isnan(lag_value):
                            lag_values_dict[station_name][channel_name] = lag_value
                    else:
                        logger.warning(
                            "channel %s is not available for station %s in this correlation file",
                            channel_name,
                            station_name,
                        )
            else:
                logger.warning(
                    "stations %s is not available in this correlation file",
                    station_name,
                )

        return lag_values_dict

    def _get_single_event_pair_corr_values(
        self,
        event_index_a: int,
        event_index_b: int,
        stations: Literal["all"] | List[str] = "all",
        channels: Literal["all", "all_horiz", "all_vert"] | List[str] = "all",
        horizontal_channels_postfix: Tuple[str] = ("E", "N", "1", "2"),
        vertical_channels_postfix: Tuple[str] = ("Z", "3"),
    ) -> Dict[str, Dict[str, float]]:
        corr_values_dict = {}

        # dynamically get all available station names, or not
        if stations == "all":
            station_names = self.stations
        else:
            station_names = stations

        for station_name in station_names:
            if station_name in self.stations:
                corr_values_dict[station_name] = {}

                # dynamically get all available channel names, or not
                if (
                    channels == "all"
                    or channels == "all_horiz"
                    or channels == "all_vert"
                ):
                    channel_names = []
                    for channel_name in self[station_name].channels:
                        if channels == "all_horiz" and not channel_name.endswith(
                            tuple(horizontal_channels_postfix)
                        ):
                            continue  # skip iteration if not horizontal channel code
                        elif channels == "all_vert" and not channel_name.endswith(
                            tuple(vertical_channels_postfix)
                        ):
                            continue  # skip iteration if not vertical channel code

                        channel_names.append(channel_name)
                else:
                    channel_names = channels

                for channel_name in channel_names:
                    if channel_name in self[station_name].channels:
                        corr_value = self[station_name][channel_name].corr_values[
                            event_index_a, event_index_b
                        ]

                        if not isnan(corr_value):
                            corr_values_dict[station_name][channel_name] = corr_value
                    else:
                        logger.warning(
                            "channel %s is not available for station %s in this correlation file",
                            channel_name,
                            station_name,
                        )
            else:
                logger.warning(
                    "stations %s is not available in this correlation file",
                    station_name,
                )

        return corr_values_dict

    ### export

    def to_dtcc(
        self,
        outfile: str | Path = "./dt.cc",
        event_id_mapping: Dict[str, str] | Literal["index"] | None = None,
        lower_triangle: bool = True,
        stations: Literal["all"] | List[str] = "all",
        channels: Literal["all", "all_horiz", "all_vert"] | List[str] = "all",
        min_corr_value: float = 0,
        weight_value_type: Literal[
            "corr_squared", "signed_corr_squared"
        ] = "corr_squared",
        horizontal_channels_postfix: Tuple[str] = ("E", "N", "1", "2"),
        vertical_channels_postfix: Tuple[str] = ("Z", "3"),
        tempdir: str | Path = "./.dtcc_chunks",
        multiprocessing: bool = False,
        num_processes: int = 1,
    ):
        """Writes a differential time table (:code:`dt.cc`) file, as used in double difference relocation programs such as HypoDD, Growclust and DDsync+GraphSplit.

        Args:
            outfile: File name that will be output to.
            event_id_mapping: Mapping of event IDs to the outputs in the :code:`dt.cc` file, will retain original IDs from the input catalog when set to None, can be set to 'index' where it will generate a new indexing (starting at one), that is ordered by increasing origin time of the events, or a custom mapping dictionary can be provided.
            lower_triangle: Whether the output should only output the lower triangle of the correlation/lag matrix (i.e. assume that all events were correlated to themselves and hence duplicates exist).
            stations: Selection of stations that should be written to the output file, defaults to exporting all stations present in the correlation file.
            channels: Selection of channels that should be written to the output file, defaults to exporting all channels present in the correlation file.
            min_corr_value: Minimum value for the correlation value to be written to the output file.
            weight_value_type: Output weight calculation, defaults to the correlation value squared, can be set to :code:`corr_value * abs(corr_value)` to have a signed squared correlation value.
            horizontal_channels_postfix: The last character of the channel IDs that are used to identify whether a channel is horizontal or not.
            vertical_channels_postfix: The last character of the channel IDs that are used to identify whether a channel is vertical or not.
            tempdir: Directory for temporary dt.cc chunks, for the chunked processing of the file.
            multiprocessing: Whether the exporting is run in parallel using multiprocessing.
            num_processes: The number of processes spun up for running the exporting, when multiprocessing is selected. Setting to 1 will override the multiprocessing argument and run the exporting serially.
        """

        logger.info(
            f"--- Exporting all differential times for the selected correlation file ---"
        )

        # ensure arg types
        outfile = Path(outfile)
        tempdir = Path(tempdir)

        logger.info(f"               out file: {outfile}")
        logger.info(f"               temp dir: {tempdir}")

        # retrieve metadata from file
        event_indices = [int(index) for index in self.metadata.events.keys()]

        # start assigning chunks for processing
        ### NOTE: also necessary for serial processing as not working chunkwise is significantly slower due to continual de-compression of chunk files

        max_event_index = event_indices[-1]

        chunks_to_process = get_chunks_to_process(
            max_event_index, self.chunksize, lower_triangle
        )

        logger.info(f"    # chunks to process: {len(chunks_to_process)}")

        time_A = time.time()

        if not multiprocessing or num_processes == 1:  # serial processing
            for primary_event_slice, secondary_event_slice in chunks_to_process:
                time_a = time.time()

                self._write_dtcc_file(
                    outfile=tempdir
                    / (
                        outfile.stem
                        + f"_{primary_event_slice[0]}_{primary_event_slice[1]}_vs_{secondary_event_slice[0]}_{secondary_event_slice[1]}"
                        + outfile.suffix
                    ),
                    event_id_mapping=event_id_mapping,
                    lower_triangle=lower_triangle,
                    primary_event_slice=primary_event_slice,
                    secondary_event_slice=secondary_event_slice,
                    stations=stations,
                    channels=channels,
                    min_corr_value=min_corr_value,
                    weight_value_type=weight_value_type,
                    horizontal_channels_postfix=horizontal_channels_postfix,
                    vertical_channels_postfix=vertical_channels_postfix,
                )

                time_b = time.time()

                logger.info(
                    f"--- Exported event indices {primary_event_slice[0]} to {primary_event_slice[1]} against {secondary_event_slice[0]} to {secondary_event_slice[1]}, took {time_b - time_a:.3g} s"
                )

        else:  # if multiprocessing

            # logger.info(
            #     f"--- Exported event indices {primary_event_slice[0]} to {primary_event_slice[1]} against {secondary_event_slice[0]} to {secondary_event_slice[1]}, took {time_b - time_a:.3g} s"
            # )

            shared_params = [
                self.filename,
                self.chunksize,
                self.shardsize,
                tempdir,
                outfile,
                event_id_mapping,
                lower_triangle,
                stations,
                channels,
                min_corr_value,
                weight_value_type,
                horizontal_channels_postfix,
                vertical_channels_postfix,
            ]

            # ensure we are forking
            set_start_method("fork", force=True)

            pool = Pool(processes=num_processes)

            pool.starmap(
                _write_dtcc_parallel,
                [
                    (
                        primary_event_slice,
                        secondary_event_slice,
                        *shared_params,
                    )
                    for primary_event_slice, secondary_event_slice in chunks_to_process
                ],
            )

        time_B = time.time()

        logger.info(f"Exported all event indices, total time {time_B - time_A:.3g} s")

        logger.info(f"Collecting partial files")

        time_a = time.time()

        with outfile.open("wb") as wfd:
            for partial_file in sorted(tempdir.glob("*")):
                with partial_file.open("rb") as fd:
                    copyfileobj(fd, wfd)

        rmtree(tempdir)

        time_b = time.time()

        logger.info(
            f"Collected all partial files in {outfile}, took {time_b - time_a:.3g} s"
        )

    def _write_dtcc_file(
        self,
        outfile: Path = "./dt.cc",
        event_id_mapping: Dict[str, str] | Literal["index"] | None = None,
        lower_triangle: bool = True,
        primary_event_slice: Literal["all"] | Tuple[int, int] = "all",
        secondary_event_slice: Literal["all"] | Tuple[int, int] = "all",
        stations: Literal["all"] | List[str] = "all",
        channels: Literal["all", "all_horiz", "all_vert"] | List[str] = "all",
        min_corr_value: float = 0,
        weight_value_type: Literal[
            "corr_squared", "signed_corr_squared"
        ] = "corr_squared",
        horizontal_channels_postfix: Tuple[str] = ("E", "N", "1", "2"),
        vertical_channels_postfix: Tuple[str] = ("Z", "3"),
    ):
        # retrieve metadata from file
        events = self.metadata.events

        catalog = self.metadata["catalog"]

        event_indices = [int(index) for index in events.keys()]

        # event_id_mapping
        if event_id_mapping == "index":
            key_times = [[k, catalog[v]["origin"]["time"]] for k, v in events.items()]

            key_times.sort(key=lambda x: x[1])

            event_id_mapping = {k_t[0]: i + 1 for i, k_t in enumerate(key_times)}

            self.metadata.id_mapping = {
                events[k]: v for k, v in event_id_mapping.items()
            }

            self.root.attrs["id_mapping"] = self.metadata.id_mapping
        elif event_id_mapping is None:
            event_id_mapping = events

        # make out directory if necessary
        if not outfile.parent.exists():
            outfile.parent.mkdir(exist_ok=True, parents=True)

        # assign which indices to process, slice if necessary
        primary_event_indices = (
            event_indices
            if primary_event_slice == "all"
            else event_indices[primary_event_slice[0] : primary_event_slice[1] + 1]
        )

        secondary_event_indices = (
            event_indices
            if secondary_event_slice == "all"
            else event_indices[secondary_event_slice[0] : secondary_event_slice[1] + 1]
        )

        # get values in chunk
        corr_values_array, lag_values_array, station_channel_index = (
            self._get_chunked_event_pair_corr_and_lag_values(
                primary_event_slice,
                secondary_event_slice,
                stations=stations,
                channels=channels,
                horizontal_channels_postfix=horizontal_channels_postfix,
                vertical_channels_postfix=vertical_channels_postfix,
            )
        )

        # open file and run loop
        with outfile.open("+w") as dt_file:
            for event_index_a in primary_event_indices:
                for event_index_b in (
                    [
                        event_index
                        for event_index in secondary_event_indices
                        if event_index < event_index_a
                    ]
                    if lower_triangle
                    else secondary_event_indices
                ):
                    # retrieve events
                    event_a = catalog[events[str(event_index_a)]]

                    event_b = catalog[events[str(event_index_b)]]

                    # unpack corr values
                    corr_values = {}
                    lag_values = {}

                    for index, station_channel in enumerate(station_channel_index):
                        station, channel = station_channel

                        if station not in corr_values:
                            corr_values[station] = {}

                        if station not in lag_values:
                            lag_values[station] = {}

                        corr_values[station][channel] = corr_values_array[
                            event_index_a - primary_event_slice[0],
                            event_index_b - secondary_event_slice[0],
                            index,
                        ]

                        lag_values[station][channel] = lag_values_array[
                            event_index_a - primary_event_slice[0],
                            event_index_b - secondary_event_slice[0],
                            index,
                        ]

                    # write single pair to file
                    _write_single_event_pair_to_dtcc(
                        dt_file,
                        corr_values,
                        lag_values,
                        event_index_a,
                        event_index_b,
                        event_id_mapping=event_id_mapping,
                        event_a=event_a,
                        event_b=event_b,
                        min_corr_value=min_corr_value,
                        weight_value_type=weight_value_type,
                        horizontal_channels_postfix=horizontal_channels_postfix,
                        vertical_channels_postfix=vertical_channels_postfix,
                    )

        return event_id_mapping

    def to_catalog_file(
        self,
        outfile: str | Path = "./catalog.txt",
        format: Literal["ddsync"] = "ddsync",
    ):
        raise NotImplementedError()
        # ensure type
        outfile = Path(outfile)

        # get metadata
        events = self.attrs["events"]

        catalog = self.attrs["catalog"]

        with outfile.open("w+") as destination:
            for event_id in events.values():
                event = catalog[event_id]

                print([key for key in event.keys()])

                print(event["origin"])

                # destination.write(line)
