#!/bin/sh
# Start the service named by the first argument or MANUSCRIPT_SERVICE (api | ui);
# any other arguments run as a CLI command, e.g. `docker run IMAGE stats`.
set -e

if [ "${MANUSCRIPT_DEMO_DATA:-false}" = "true" ]; then
    manuscript demo
fi

service="${1:-$MANUSCRIPT_SERVICE}"
case "$service" in
    api)
        exec manuscript serve --host 0.0.0.0 --port "${PORT:-8000}"
        ;;
    ui)
        # Run Streamlit directly, not through `manuscript ui`, so it is PID 1
        # and receives the container's stop signal.
        app="$(python -c 'import manuscript_digitizer.ui as m, os; print(os.path.dirname(m.__file__))')/app.py"
        exec python -m streamlit run "$app" --server.address 0.0.0.0 --server.port "${PORT:-8501}"
        ;;
    *)
        exec manuscript "$@"
        ;;
esac
