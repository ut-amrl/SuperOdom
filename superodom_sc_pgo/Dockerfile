# Build only the backend against the existing SuperOdom dependencies.
# Context: SuperOdom repository root.
ARG BASE_IMAGE=localhost/memo/superodom:ros2-spot-134858f-imu-v5
FROM ${BASE_IMAGE}
SHELL ["/bin/bash", "-c"]
COPY superodom_sc_pgo /ws/src/SuperOdom/superodom_sc_pgo
RUN /bin/bash -lc 'source /opt/ros/humble/setup.bash && source /ws/install/setup.bash \
    && cd /ws && MAKEFLAGS=-j2 colcon build --packages-select superodom_sc_pgo \
    --parallel-workers 1 --cmake-args -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTING=ON \
    && cd /ws/build/superodom_sc_pgo && ctest --output-on-failure'
LABEL org.superodom.sc-pgo="offline-v1"
