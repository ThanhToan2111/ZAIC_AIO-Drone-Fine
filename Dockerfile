FROM pytorch/pytorch:1.12.1-cuda11.3-cudnn8-devel

# set locale, install needed system deps
RUN apt-get update && apt-get install -y \
    python3-pip python3-opencv libgl1-mesa-glx libglib2.0-0 \
    vim && rm -rf /var/lib/apt/lists/*

WORKDIR /code

# Copy code and saved models into container
COPY code/ /code/
COPY saved_models/ /code/saved_models/

# install python deps
RUN pip3 install --upgrade pip
RUN pip3 install -r /code/requirements.txt

# default entry is predict.sh for local testing
ENTRYPOINT ["/bin/bash", "/code/predict.sh"]
