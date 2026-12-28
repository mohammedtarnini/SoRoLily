# Open the body editor, optionally on an existing file:
#   julia --project=. tools/body_editor.jl [coupling_examples/2D/Turek_Benchmark/body.toml]
using SoRoLily

path = isempty(ARGS) ? joinpath(pwd(), "body.toml") : abspath(first(ARGS))
editor = if isfile(path)
    data = load_body(path)
    open_body_editor(data.specification; data.motions, data.variables, path)
else
    open_body_editor(; path)
end
wait(Base.invokelatest(display, editor.figure))
