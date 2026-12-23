# MLX is built for Apple silicon, on whichever Mac: it takes the one it is
# built on for the one it is for.
set(CMAKE_SYSTEM_NAME Darwin)
set(CMAKE_SYSTEM_PROCESSOR arm64)
set(CMAKE_OSX_ARCHITECTURES arm64)
