import warnings
from functools import cached_property
from pathlib import Path
from typing import Dict, List

import zarr
from obspy import Catalog, UTCDateTime
from obspy.core.event import Event as ObspyEvent
from obspy.core.event import (
    Magnitude,
    Origin,
    Pick,
    ResourceIdentifier,
    WaveformStreamID,
)
from zarr import Array

from ..util import ensure_unique_values
from .util import IDmapper


class ChannelGroup(zarr.Group):
    """Wrapper class for :code:`zarr.Group` (`doc <https://zarr.readthedocs.io/en/stable/api/zarr/group/#zarr.Group>`_)  to add functionality for the :code:`.zarr`-file structure used by QuakeCorrelate.

    Comprises of a group for each channel that has been correlated for. It contains arrays for the correlation values and lag values, if the computation has run.
    """

    def __init__(self, GroupInstance: zarr.Group):
        super(ChannelGroup, self).__init__(GroupInstance._async_group)
        self.channel: str = str(Path(self.name).stem).replace("/", "")
        """The channel ID of the group"""

        # make attributes for available arrays
        self.corr_values: Array = self["corr_values"] if "corr_values" in self else None
        """The :code:`.zarr`-array instance containing the computed correlation values."""
        self.lag_values: Array = self["lag_values"] if "lag_values" in self else None
        """The :code:`.zarr`-array instance containing the computed lag values, in seconds."""


class StationGroup(zarr.Group):
    """Wrapper class for :code:`zarr.Group` (`doc <https://zarr.readthedocs.io/en/stable/api/zarr/group/#zarr.Group>`_) to add functionality for the :code:`.zarr`-file structure used by QuakeCorrelate.

    Comprises of a group for each station containing groups for each channel that has been correlated for.
    """

    def __init__(self, GroupInstance: zarr.Group):
        super(StationGroup, self).__init__(GroupInstance._async_group)
        self.channels: List[str] = [channel_name for channel_name, _ in self.members()]
        """List of channel IDs listed for the station ID associated with this group"""
        self.station: str = str(self.name).replace("/", "")
        """The station ID of the group"""

    def __getitem__(self, path):
        return ChannelGroup(super().__getitem__(path))

    def __iter__(self):
        for _, channel_group in self.members():
            yield ChannelGroup(channel_group)


class CorrelationFileMetadata:
    """Wrapper class for a number of metadata parameters for the Correlation File object.

    They alias properties set in the attributes table of the .zarr file"""

    def __init__(self, zarr_file_attributes: zarr.Group.attrs):

        self.attrs = zarr_file_attributes

        # get attributes
        if not "catalog" in self.attrs:
            self.catalog = Catalog()

        if "id_mapping" in self.attrs:
            self.id_mapping: Dict | None = self.attrs["id_mapping"]
            """Mapping of event IDs to an index-based (starting at 1), sorted by origin times. Will be :code:`None` unless an index-based mapping was requested for an export to a dt.cc file."""
        else:
            self.id_mapping: Dict | None = None

    def __getitem__(self, key):
        return self.attrs[key]

    ### Catalog
    @property
    def catalog(self) -> Catalog:
        """An Obspy Catalog containing all metadata for the events to be correlated,
        that is automatically translated to the metadata of the correlation file as a serialized JSON.

        Must include at least one Origin, Magnitude, and the relevant Picks for the streams that are correlated.

        Will simplify any catalog to only use one (preferred) Origin and Magnitude and removes uncertainties, are they are not used in processing.

        Written so an Obspy catalog can be reconstructed easily using built-in functions.

        Arguments:
            catalog: Obspy :code:`Catalog` object that is to be written to the metadata. Must include at least one :code:`Origin`, :code:`Magnitude` and the :code:`Pick` objects for the streams to be correlated.
        """

        # get JSON catalog from .zarr file attributes
        keyed_catalog_dict = self.attrs["catalog"]

        # init empty Catalog
        catalog = Catalog()

        for event_dict in keyed_catalog_dict.values():
            event = Event()

            event.from_metadata(event_dict)

            # Add event_index if events present
            if event_dict["resource_id"]["id"] in list(self.events.values()):
                id_mapper = {val: key for key, val in self.events.items()}
                event.event_index = id_mapper[event_dict["resource_id"]["id"]]

            # # EventID
            # event.resource_id = ResourceIdentifier(event_dict["resource_id"]["id"])

            # # Add event_index if events present
            # if event_dict["resource_id"]["id"] in list(self.events.values()):
            #     id_mapper = {val: key for key, val in self.events.items()}
            #     event.event_index = id_mapper[event_dict["resource_id"]["id"]]

            # # Origin
            # origin = Origin()
            # origin.longitude = event_dict["origin"]["longitude"]
            # origin.latitude = event_dict["origin"]["latitude"]
            # origin.depth = event_dict["origin"]["depth"]
            # origin.time = UTCDateTime(event_dict["origin"]["time"])

            # event.origins.append(origin)

            # event.preferred_origin_id = origin.resource_id.id

            # # Magnitude
            # magnitude = Magnitude()
            # magnitude.mag = event_dict["mag"]

            # event.magnitudes.append(magnitude)

            # event.preferred_magnitude_id = magnitude.resource_id.id

            # # Picks
            # for pick_dict in event_dict["picks"]:
            #     pick = Pick()

            #     pick.time = UTCDateTime(pick_dict["time"])

            #     pick.phase_hint = pick_dict["phase_hint"]

            #     pick.waveform_id = WaveformStreamID(
            #         station_code=pick_dict["station_name"],
            #         channel_code=pick_dict["channel_name"],
            #     )

            #     event.picks.append(pick)

            catalog.append(event)

        return catalog

    @catalog.setter
    def catalog(self, value: Catalog):
        """Updates the catalog object to the provided object"""
        catalog = value

        keyed_catalog_dict = {}

        for event in catalog:
            event_id = event.resource_id.id

            event_dict = {}

            # add resource_id as separate field
            event_dict["resource_id"] = {}

            event_dict["resource_id"]["id"] = event_id

            # add origin information
            if event.preferred_origin():
                origin = event.preferred_origin()
            elif event.magnitudes:
                origin = event.origins[0]
            else:
                raise ValueError("No Origins present")

            if origin:
                event_dict["origin"] = {
                    "time": origin.time.isoformat(),
                    "longitude": origin.longitude,
                    "latitude": origin.latitude,
                    "depth": origin.depth,
                }

            if event.preferred_magnitude().mag:
                magnitude = event.preferred_magnitude().mag
            elif event.magnitudes:
                magnitude = event.magnitudes[0].mag
            else:
                raise ValueError("No Magnitudes present")

            if magnitude:
                event_dict["mag"] = magnitude

            picks = []

            if event.picks:
                for pick in event.picks:
                    picks.append(
                        {
                            "station_name": pick.waveform_id.station_code,
                            "channel_name": pick.waveform_id.channel_code,
                            "phase_hint": pick.phase_hint,
                            "time": pick.time.isoformat(),
                        }
                    )
            else:
                raise ValueError("No Picks present")

            event_dict["picks"] = picks

            keyed_catalog_dict[event_id] = event_dict

        self.attrs["catalog"] = keyed_catalog_dict

        # make attribute
        self._catalog = self.attrs["catalog"]

    @catalog.deleter
    def catalog(self):
        """Empties the catalog and completely resets"""
        self.catalog = Catalog()

    @property
    def indexed_catalog(self):
        if self.events:
            return IndexedCatalog(self["catalog"], self.events)
        else:
            return IndexedCatalog(self["catalog"])

    ### Stations
    @property
    def stations(self) -> IDmapper:
        """ID mapper for Station IDs.

        Must include at least all the station IDs that are to be correlated for.

        Will merge any newly provided stations IDs and assign a new index.

        To fully update the list :python:`del CorrelationFileMetadata.stations` has to be run first.

        Arguments:
            stations (List | IDmapper):  List of station IDs (e.g. :code:`STA`, :code:`STAT`) that are to be written to the metadata, or an existing ID mapper instance. Must include all the station IDs that are to be correlated for.
        """
        if "stations" in self.attrs:
            return IDmapper(self.attrs["stations"])
        else:
            return IDmapper({})

    @stations.setter
    def stations(self, stations: List[str] | IDmapper):
        if isinstance(stations, IDmapper):
            stations = list(IDmapper.keys())

        # ensure sorting
        stations.sort()

        # insert stations into attributes
        if not self.stations:  # if not old values exist just insert
            keyed_station_dict = ensure_unique_values(
                {str(index): str(station) for index, station in enumerate(stations)}
            )
        else:  # combine both dictionaries, with new keys
            keyed_station_dict_old = self.attrs["stations"]

            max_index = max([int(key) for key in keyed_station_dict_old.keys()])

            keyed_station_dict_new = ensure_unique_values(
                {
                    str(index + 1 + max_index): str(station)
                    for index, station in enumerate(stations)
                }
            )

            keyed_station_dict = ensure_unique_values(
                keyed_station_dict_old | keyed_station_dict_new
            )  # by appending to end we ensure proper ordering

        # insert into attributes
        self.attrs["stations"] = keyed_station_dict

    @stations.deleter
    def stations(self):
        self.attrs["stations"] = {}

    ### Channels
    @property
    def channels(self) -> IDmapper:
        """ID mapper for Channel IDs.

        Must include at least all the channel IDs that are to be correlated for.

        Will merge any newly provided channel IDs and assign a new index.

        To fully update the list :python:`del CorrelationFileMetadata.channel` has to be run first.

        Arguments:
            stations: List of channel IDs (e.g. :code:`HHZ`, :code:`EHN`) that are to be written to the metadata, or an existing ID mapper instance. Must include all the channel IDs that are to be correlated for.
        """
        if "channels" in self.attrs:
            return IDmapper(self.attrs["channels"])
        else:
            return IDmapper({})

    @channels.setter
    def channels(self, channels: List[str]):
        if isinstance(channels, IDmapper):
            channels = list(IDmapper.keys())

        # ensure sorting
        channels.sort()

        # insert channels into attributes
        if "channels" not in self.attrs:  # if not old values exist just insert
            keyed_channel_dict = ensure_unique_values(
                {str(index): str(channel) for index, channel in enumerate(channels)}
            )
        else:  # combine both dictionaries, with new keys
            keyed_channel_dict_old = self.attrs["channels"]

            max_index = max([int(key) for key in keyed_channel_dict_old.keys()])

            keyed_channel_dict_new = ensure_unique_values(
                {
                    str(index + 1 + max_index): str(channel)
                    for index, channel in enumerate(channels)
                }
            )

            keyed_channel_dict = ensure_unique_values(
                keyed_channel_dict_old | keyed_channel_dict_new
            )  # by appending to end we ensure proper ordering

        # insert into attributes
        self.attrs["channels"] = keyed_channel_dict

    @channels.deleter
    def channels(self):
        self.attrs["channels"] = {}

    @property
    def events(self) -> IDmapper:
        """ID mapper for event IDs.

        Must include at least all the event IDs that are to be correlated for. These IDs must correspond to the various :code`Event.resource_id.id()` for the Catalog object embedded in the metadata.
        Will assigns internal integer indices to the events that correspond to the index in the, e.g., correlation and lag matrices.

        Will merge any newly provided event IDs and assign a new index.

        To fully update the list :python:`del CorrelationFileMetadata.event` has to be run first.

        Arguments:
            events: List of events IDs (e.g. :code:`20170415_test_event`) that are to be written to the metadata, or an existing ID mapper instance. Must include all the event IDs that are to be correlated for.
        """
        if "events" in self.attrs:
            return IDmapper(self.attrs["events"])
        else:
            return IDmapper({})

    @events.setter
    def events(self, events: List[str]):
        if isinstance(events, IDmapper):
            events = list(IDmapper.keys())

        # ensure sorting
        events.sort()

        # insert events into attributes
        if "events" not in self.attrs:  # if not old values exist just insert
            keyed_event_dict = ensure_unique_values(
                {str(index): str(event) for index, event in enumerate(events)}
            )
        else:  # combine both dictionaries, with new keys
            keyed_event_dict_old = self.attrs["events"]

            max_index = max([int(key) for key in keyed_event_dict_old.keys()])

            keyed_event_dict_new = ensure_unique_values(
                {
                    str(index + 1 + max_index): str(event)
                    for index, event in enumerate(events)
                }
            )

            keyed_event_dict = ensure_unique_values(
                keyed_event_dict_old | keyed_event_dict_new
            )  # by appending to end we ensure proper ordering

        # insert into attributes
        self.attrs["events"] = keyed_event_dict

    @events.deleter
    def events(self):
        self.attrs["events"] = {}


class Event(ObspyEvent):
    """Subclass of Obspy Event to include QuakeCorrelate properties.

    Bases Obspy.Event, for docs refer to Obspy."""

    def __init__(self, *args, event_index: int | None = None, **kwargs):
        super().__init__(args, **kwargs)

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.defaults = self.defaults | {"event_index": None}

        self.event_index = event_index

    def from_metadata(self, event_dict):
        # EventID
        self.resource_id = ResourceIdentifier(event_dict["resource_id"]["id"])

        # Origin
        origin = Origin()
        origin.longitude = event_dict["origin"]["longitude"]
        origin.latitude = event_dict["origin"]["latitude"]
        origin.depth = event_dict["origin"]["depth"]
        origin.time = UTCDateTime(event_dict["origin"]["time"])

        self.origins.append(origin)

        self.preferred_origin_id = origin.resource_id.id

        # Magnitude
        magnitude = Magnitude()
        magnitude.mag = event_dict["mag"]

        self.magnitudes.append(magnitude)

        self.preferred_magnitude_id = magnitude.resource_id.id

        # Picks
        for pick_dict in event_dict["picks"]:
            pick = Pick()

            pick.time = UTCDateTime(pick_dict["time"])

            pick.phase_hint = pick_dict["phase_hint"]

            pick.waveform_id = WaveformStreamID(
                station_code=pick_dict["station_name"],
                channel_code=pick_dict["channel_name"],
            )

            self.picks.append(pick)

        return self


class IndexedCatalog:
    """Obspy Catalog-like object that is a catalog of Events which is indexed by event ID.

    This enables rapid indexing without having to loop through the entire catalogue list.

    Will cache the processed catalog upon opening, but fastest is (if only a few events are accessed)
    to use the indexing at letting the catalogue produce Events on-the-fly from the CorrelationFile metadata dictionaries.
    """

    def __init__(self, metadata_dict, event_id_mapper: IDmapper | None = None):
        self.dict = metadata_dict

        self.event_id_mapper = event_id_mapper

    def __getitem__(self, index):
        if isinstance(index, int) and self.event_id_mapper:
            event = Event().from_metadata(self.dict[self.event_id_mapper[index]])

            event.event_index = self.event_id_mapper.inverted[event.resource_id.id]

            return event
        else:
            if self.event_id_mapper:
                event.event_index = self.event_id_mapper.inverted[event.resource_id.id]

            return Event().from_metadata(self.dict[index])

    def __iter__(self):
        for event in self.dict.values():
            yield event

    def __str__(self, print_all=False):
        """
        Returns short summary string of the current catalog.

        It will contain the number of Events in the Catalog and the return
        value of each Event's :meth:`~obspy.core.event.event.Event.__str__`
        method.

        :type print_all: bool, optional
        :param print_all: If True, all events will be printed, otherwise a
            maximum of ten event will be printed.
            Defaults to False.
        """
        out = str(len(self.dict)) + " Event(s) in IndexedCatalog:\n"
        if len(self.dict) <= 10 or print_all is True:
            out += "\n".join(
                [
                    Event().from_metadata(ev_dict).short_str()
                    for ev_dict in self.dict.values()
                ]
            )
        else:
            out += "\n".join(
                [
                    Event().from_metadata(ev_dict).short_str()
                    for ev_dict in list(self.dict.values())[:2]
                ]
            )
            out += "\n...\n"
            out += "\n".join(
                [
                    Event().from_metadata(ev_dict).short_str()
                    for ev_dict in list(self.dict.values())[-2:]
                ]
            )
            out += (
                "\nTo see all events call "
                + "'print(IndexedCatalogObject.__str__(print_all=True))'"
            )
        return out

    @cached_property
    def events_dict(self) -> Dict:
        events_dict = {}
        for event_id, event_dict in self.dict.items():
            event = Event().from_metadata(event_dict)

            if self.event_id_mapper:
                event.event_index = self.event_id_mapper.inverted[event.resource_id.id]

            self.dict[event_id] = event
        return events_dict

    def values(self):
        """Exposes the internal Dict's :code:`values()` method."""
        return self.events_dict.values()

    def items(self):
        """Exposes the internal Dict's :code:`items()` method."""
        return self.events_dict.items()

    def keys(self):
        """Exposes the internal Dict's :code:`keys()` method."""
        return self.events_dict.keys()
