from fence import VirtualFence


# Horizontal fence
fence = VirtualFence(
    point1=(100, 500),
    point2=(1800, 500)
)


# Simulate one person moving downward
track_id = 1

positions = [
    (500, 400),
    (500, 420),
    (500, 450),
    (500, 480),
    (500, 510),
    (500, 540),
]


for position in positions:

    direction = fence.check_crossing(
        track_id,
        position
    )

    print(
        f"Position={position} | "
        f"Crossing={direction}"
    )