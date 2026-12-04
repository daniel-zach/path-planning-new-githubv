FROM python:3.12-slim

LABEL name={NAME}
LABEL version={VERSION}

WORKDIR /opt/path-planning/

# Install the package (and its dependencies) first to profit from the layer cache
COPY pyproject.toml README.md LICENSE.txt ./
COPY src ./src
RUN pip install --no-cache-dir -e ".[dev,notebook]"

COPY . .

EXPOSE 8888
CMD ["naboo", "--help"]
