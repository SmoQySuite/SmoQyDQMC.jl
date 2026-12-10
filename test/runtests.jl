using TestItemRunner

# Every test item belongs to exactly one of four groups, given by its tag:
#   :unit      - unit tests checking that the package behaves correctly when used correctly
#   :errors    - unit tests checking that incorrect input is caught by an error being thrown
#   :tutorials - integration tests running the tutorial scripts in tutorials/
#   :examples  - integration tests running the example scripts in examples/
const TEST_GROUPS = (:unit, :errors, :tutorials, :examples)

# The groups to run are given as test arguments, for example
#   Pkg.test("SmoQyDQMC"; test_args = ["unit", "errors"])
# or
#   julia --project=test test/runtests.jl unit errors
# All groups are run when no test arguments are given.
function selected_test_groups(args)

    # run all groups by default
    if isempty(args)
        return TEST_GROUPS
    end

    # check the requested groups exist
    groups = Tuple(Symbol(lowercase(strip(arg))) for arg in args)
    unknown_groups = setdiff(groups, TEST_GROUPS)
    if !isempty(unknown_groups)
        throw(ArgumentError("Unknown test groups $(unknown_groups), the test groups are $(TEST_GROUPS)."))
    end

    return groups
end

const SELECTED_TEST_GROUPS = selected_test_groups(ARGS)
@info "Running test groups $(SELECTED_TEST_GROUPS)"

# Returns whether a test item is in one of the selected groups,
# throwing an error if the test item does not belong to exactly one group.
function in_selected_test_groups(testitem)
    groups = intersect(testitem.tags, TEST_GROUPS)
    if length(groups) != 1
        error("""The test item "$(testitem.name)" in $(testitem.filename) must have exactly one of the tags $(TEST_GROUPS).""")
    end
    return groups[1] in SELECTED_TEST_GROUPS
end

@run_package_tests filter = in_selected_test_groups