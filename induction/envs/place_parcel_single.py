from .place_parcels_base import place_parcels_base


class place_parcel_single(place_parcels_base):
    PARCEL_NUM = 1
    SINGLE_PARCEL = True
    SAME_SHAPE = False
