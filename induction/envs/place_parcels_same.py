from .place_parcels_base import place_parcels_base


class place_parcels_same(place_parcels_base):
    PARCEL_NUM = 2
    SINGLE_PARCEL = False
    SAME_SHAPE = True
    SERIAL_REPEAT = True
