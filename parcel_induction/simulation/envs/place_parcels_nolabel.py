from .place_parcels_conveyor import place_parcels_conveyor


class place_parcels_nolabel(place_parcels_conveyor):
    PARCEL_NUM = 2
    REQUIRE_LABEL_UP = True
    SINGLE_PARCEL = False
    LABEL_DOWN_PROB = 0.0
    SERIAL_REPEAT = True
