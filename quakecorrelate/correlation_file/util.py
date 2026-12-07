from pyproj.transformer import Transformer
import quakecorrelate as qc
import numpy as np
from matplotlib.pyplot import figure
from .classes import CorrelationFileMetadata
from ..util import get_chunks_to_process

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

        geocentric_catalog[event_index] = {"X": coords[0], "Y": coords[1], "Z": coords[2]}

    # calculate distances

    distance_matrix = np.empty(
        (len(metadata.events), len(metadata.events))
    )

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

def find_cross_channel_maximum(correlation_file, chunksize):
    # retrieve metadata from file
    event_indices = [int(index) for index in correlation_file.metadata.events.keys()]

    # start assigning chunks for processing
    ### NOTE: also necessary for serial processing as not working chunkwise is significantly slower due to continual de-compression of chunk files

    max_event_index = event_indices[-1]

    chunks_to_process = get_chunks_to_process(
        max_event_index, correlation_file.chunksize
    )
    
    # find maxima

    maximum_matrix = np.empty(
        (len(correlation_file.metadata.events), len(correlation_file.metadata.events))
    )

    maximum_matrix[:] = np.nan
    
    for primary_event_slice, secondary_event_slice in chunks_to_process:
        # get values in chunk
        corr_values_array, lag_values_array, station_channel_index = (
            correlation_file._get_chunked_event_pair_corr_and_lag_values(
                primary_event_slice,
                secondary_event_slice,
                stations=stations,
                channels=channels,
                horizontal_channels_postfix=horizontal_channels_postfix,
                vertical_channels_postfix=vertical_channels_postfix,
            )
        )

    # for primary_event_index, primary_coords in geocentric_catalog.items():
    #     primary_event_index = int(primary_event_index)

    #     # print("PRIMARY", primary_event_index)

    #     for secondary_event_index in range(
    #         primary_event_index
    #     ):  # up to but excluding primary
    #         secondary_coords = geocentric_catalog[str(secondary_event_index)]

    #         dist = np.sqrt(
    #             (primary_coords["X"] - secondary_coords["X"])
    #             * (primary_coords["X"] - secondary_coords["X"])
    #             + (primary_coords["Y"] - secondary_coords["Y"])
    #             * (primary_coords["Y"] - secondary_coords["Y"])
    #             + (primary_coords["Z"] - secondary_coords["Z"])
    #             * (primary_coords["Z"] - secondary_coords["Z"])
    #         )

    #         distance_matrix[primary_event_index, secondary_event_index] = dist

    return maximum_matrix


# composite_group = correlation_file.root.create_group(".composite")

# composite_group.create_array(
#     "distances",
#     data=distance_matrix.astype(np.dtype("float32")),
#     chunks=(correlation_file.chunksize, correlation_file.chunksize),
#     shards=(correlation_file.shardsize, correlation_file.shardsize),
#     fill_value=np.nan,
# )

# # plot
# fig = figure(figsize=(15, 15), layout="constrained")

# ax = fig.add_subplot()

# ax.xaxis.tick_top()
# ax.xaxis.set_label_position("top")


# crmat = ax.imshow(distance_matrix, cmap="jet")

# cbar = fig.colorbar(crmat, ax=ax, shrink=0.6)
# cbar.ax.set_ylabel("distance (m)")

# ax.set_title(f"Euclidian distances")

# ax.set_xlabel("event number")
# ax.set_ylabel("event number")

# fig.savefig("distance_matrix.png")
