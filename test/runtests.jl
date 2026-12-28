# Runs the test files in separate processes, side by side.
#   julia --project=. test/runtests.jl              all files
#   julia --project=. test/runtests.jl solid cases  selected files
files = isempty(ARGS) ? ["body_builder", "solid", "coupling", "outputs", "body_editor", "cases"] : ARGS
command(file) = `$(Base.julia_cmd()) --threads=2 --project=$(dirname(@__DIR__)) $(joinpath(@__DIR__, file * ".jl"))`

results = asyncmap(files; ntasks=3) do file
    output = IOBuffer()
    passed = success(pipeline(command(file); stdout=output, stderr=output))
    println(passed ? "PASSED  " : "FAILED  ", file)
    passed || println(String(take!(output)))
    passed
end
exit(all(results) ? 0 : 1)
