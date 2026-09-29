"""
    ensure_coupling_threads(parallel_solving)

Ensure a directly executed case starts with two Julia default threads when
`parallel_solving` is true, or one when false. Call from the case before
loading solver packages; the calling script is detected automatically.

Julia cannot resize its running thread pool. If the count differs, this
function relaunches the case with the same executable, active project and
command arguments, waits for it, and exits with the child's exit status.
It returns `nothing` when the count already matches or when the case is
included from another script or an interactive session.

This prepares the threads; the case still selects sequential or concurrent
solver execution using its `parallel_solving` setting.
"""
function ensure_coupling_threads(parallel_solving::Bool)
    if isinteractive() || isempty(PROGRAM_FILE)
        return nothing
    end
    requested_threads = parallel_solving ? 2 : 1
    Threads.nthreads(:default) == requested_threads && return nothing

    # The caller's source location also identifies cases loaded with include_string.
    script = String(stacktrace()[2].file)
    abspath(PROGRAM_FILE) == abspath(script) || return nothing

    launcher = `$(Base.julia_cmd()) --threads=$requested_threads`
    project = Base.active_project()
    if project !== nothing
        launcher = `$launcher --project=$project`
    end
    script_path = abspath(script)
    println("Starting Julia with ", requested_threads,
            " default thread(s); parallel_solving=", parallel_solving)
    child = run(ignorestatus(`$launcher -- $script_path $ARGS`))
    exit(child.exitcode)
end
