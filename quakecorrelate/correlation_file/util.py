from pyproj.transformer import Transformer
import quakecorrelate as qc
import numpy as np
from matplotlib.pyplot import figure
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
