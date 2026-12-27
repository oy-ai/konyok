# konyok-plan

The planner of konyok: it tiles a typed IR graph with kernels for one call class, renders
the result as a launch trace and caches plans on disk so repeated runs skip planning.

## Usage

`konyok_plan::fuse::tile` matches graph fragments against the registered kernels for one call
class; `konyok_plan::trace::text` renders the resulting steps; `konyok_plan::cache::Plans` stores
plans keyed by the configuration hash. The plan executor (`konyok-exec`) consumes them.

## Feature flags

None.