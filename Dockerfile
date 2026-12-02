# https://docs.docker.com/reference/build-checks/invalid-default-arg-in-from/
ARG TAG=v4.2.6
FROM ghcr.io/flatland-association/flatland-baselines:${TAG}


COPY submission/ submission/
COPY core/ core/
COPY snoopy/ snoopy/
COPY scenarios/ scenarios/
COPY reinforcement_learning/ reinforcement_learning/

ENV POLICY=submission.my_policy.MyPolicy
ENV OBS_BUILDER=submission.my_observation_builder.MyObservationBuilder

# install requirements in env activated in entrypoint
RUN bash entrypoint_generic.sh python -m pip install -r submission/requirements.txt
# Snoopy's model: CPU-only PyTorch (small, no CUDA), then Stable-Baselines3 / sb3-contrib
RUN bash entrypoint_generic.sh python -m pip install --index-url https://download.pytorch.org/whl/cpu "torch>=2.14,<2.16"
RUN bash entrypoint_generic.sh python -m pip install -r submission/snoopy_fab/requirements.txt
