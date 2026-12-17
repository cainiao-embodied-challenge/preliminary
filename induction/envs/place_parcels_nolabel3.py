from .place_parcels_base import place_parcels_base


class place_parcels_nolabel3(place_parcels_base):
    PARCEL_NUM = 3
    SINGLE_PARCEL = False
    SAME_SHAPE = False
    SERIAL_REPEAT = True
