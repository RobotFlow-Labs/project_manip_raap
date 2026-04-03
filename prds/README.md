# MANIP-RAAP PRD Suite

This directory contains the execution PRDs for reproducing and integrating RAAP inside ANIMA.

## Order

1. [PRD-01 Foundation & Config](PRD-01-foundation.md)
2. [PRD-02 Core Model](PRD-02-core-model.md)
3. [PRD-03 Inference Pipeline](PRD-03-inference.md)
4. [PRD-04 Evaluation](PRD-04-evaluation.md)
5. [PRD-05 API & Docker](PRD-05-api-docker.md)
6. [PRD-06 ROS2 Integration](PRD-06-ros2.md)
7. [PRD-07 Production](PRD-07-production.md)

## Dependency Graph

`PRD-01 -> PRD-02 -> PRD-03 -> PRD-04 -> PRD-05 -> PRD-06 -> PRD-07`

`PRD-04` can start once `PRD-02` and the basic `PRD-03` inference path are in place.

## Ground Rules

- Reproduce the paper path before adapting it.
- Use `src/anima_manip_raap/` as the target package namespace.
- Keep third-party vendored dependencies out of the main package when possible.
- Benchmark against the paper tables before claiming completion.
