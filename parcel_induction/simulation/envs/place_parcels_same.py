from .place_parcels_conveyor import place_parcels_conveyor


class place_parcels_same(place_parcels_conveyor):
    PARCEL_NUM = 2
    SAME_SHAPE = True
    SINGLE_PARCEL = False
    REQUIRE_LABEL_UP = True
    LABEL_DOWN_PROB = 0.0
    SERIAL_REPEAT = True
