# capivarax solver + browser UI.  Works on Windows/macOS through Docker Desktop and on servers.
#   docker build -t capivarax .
#   docker run --rm -p 5006:5006 -v "%cd%\runs:/work" capivarax      (Windows cmd)
#   docker run --rm -p 5006:5006 -v "$PWD/runs:/work" capivarax      (Linux/macOS/PowerShell: ${PWD})
# then open http://localhost:5006.  Any CLI command works too:
#   docker run --rm -v "$PWD:/work" capivarax capivarax run input.yaml
FROM mambaorg/micromamba:2.10-ubuntu24.04

COPY --chown=$MAMBA_USER:$MAMBA_USER environment.yml /tmp/environment.yml
RUN micromamba install -y -n base -f /tmp/environment.yml && micromamba clean -a -y

COPY --chown=$MAMBA_USER:$MAMBA_USER . /opt/capivarax
ARG MAMBA_DOCKERFILE_ACTIVATE=1
RUN pip install --no-deps --no-build-isolation -e /opt/capivarax

# /work is the UI workspace; mount a host folder there to keep runs.  The examples are offered
# in the UI from /opt/capivarax/examples.
USER root
RUN mkdir -p /work && chown $MAMBA_USER:$MAMBA_USER /work
USER $MAMBA_USER
WORKDIR /work
ENV OMP_NUM_THREADS=1
EXPOSE 5006
# The server listens on all interfaces inside the container; Docker publishes it on the host's localhost.
CMD ["capivarax", "ui", "--workspace", "/work", "--address", "0.0.0.0", "--port", "5006", "--no-browser", \
     "--allow-websocket-origin", "localhost:5006", "--allow-websocket-origin", "127.0.0.1:5006"]
