from .place_parcels_conveyor import place_parcels_conveyor


class place_parcel_single(place_parcels_conveyor):
    SINGLE_PARCEL = True
    REQUIRE_LABEL_UP = True
    LABEL_DOWN_PROB = 0.0