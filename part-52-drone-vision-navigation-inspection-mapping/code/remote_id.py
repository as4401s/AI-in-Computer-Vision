"""
The number plate of a drone: the location message of remote ID has 25 bytes   (Video 52)

What it does:  packs place, height, speed and direction into 25 bytes, in the way of ASTM F3411, and reads them again.
               It sends nothing. It only shows how few bytes you need.
What it needs: only Python.
Run:           python remote_id.py
"""
import struct


def pack(direction, speed, climb, latitude, longitude, height):
    """direction in degrees, speeds in metres per second, place in degrees, height in metres"""
    west = direction >= 180                                     # one byte only goes to 255, so there is one extra bit
    fast = speed > 255 * .25
    state = 2 << 4 | west << 1 | fast                           # 2 = it is in the air
    return struct.pack(
        "<BBBBbiiHHHBBHBB",
        1 << 4 | 2,                                             # 1 byte   what kind of message, and which version
        state,                                                  # 1 byte   in the air? direction above 180? fast?
        int(direction - 180 * west),                            # 1 byte   direction
        int((speed - 255 * .25) / .75) if fast else int(speed / .25),   # 1 byte   speed, in steps of 0.25
        round(climb / .5),                                      # 1 byte   up or down
        round(latitude * 1e7),                                  # 4 bytes  place: about one centimetre exact
        round(longitude * 1e7),                                 # 4 bytes
        0,                                                      # 2 bytes  height from the air pressure (0 = not known)
        0,                                                      # 2 bytes  height from the satellites (0 = not known)
        round((height + 1000) / .5),                            # 2 bytes  height above the start
        4 << 4 | 10,                                            # 1 byte   how exact are the height and the place?
        3,                                                      # 1 byte   how exact is the speed?
        18000,                                                  # 2 bytes  time, in tenths of a second since the full hour
        2,                                                      # 1 byte   how exact is the time?
        0)                                                      # 1 byte   free


def unpack(message):
    _, state, direction, speed, climb, lat, lon, _, _, height, _, _, tenths, _, _ = struct.unpack("<BBBBbiiHHHBBHBB", message)
    return dict(direction=direction + 180 * (state >> 1 & 1), speed=speed * .75 + 255 * .25 if state & 1 else speed * .25,
                climb=climb * .5, latitude=lat / 1e7, longitude=lon / 1e7, height=height * .5 - 1000, seconds=tenths / 10)


if __name__ == "__main__":
    m = pack(direction=245, speed=8, climb=0, latitude=41.3048, longitude=-81.7512, height=52)
    print(len(m), "bytes:", m.hex(" "))
    for k, v in unpack(m).items():
        print(f"  {k}: {v}")
    print("and the sentence 'That's shorter than this sentence.' has", len("That's shorter than this sentence."), "letters")
