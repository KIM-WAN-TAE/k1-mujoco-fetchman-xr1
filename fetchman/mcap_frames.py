"""Small common MCAP writer/reader for archived and live K1 samples."""
import json

from mcap.reader import make_reader
from mcap.writer import CompressionType, Writer

CAM = "/camera/head_rgb"
STATE = "/k1/observation"
ACT = "/k1/action"
TASK = "/k1/task"
LABEL = "/fetchman/supervision"


def json_bytes(value):
    return json.dumps(value, separators=(",", ":"), allow_nan=False).encode()


class EpisodeMCAP:
    def __init__(self, stream, metadata, topics=(STATE, ACT, TASK, LABEL, CAM)):
        self.writer = Writer(stream, compression=CompressionType.NONE, enable_crcs=True, enable_data_crcs=True)
        self.writer.start(library="k1-fetchman")
        self.writer.add_metadata("k1_episode", {"json": json_bytes(metadata).decode()})
        self.channels = {}
        for name in topics:
            self.channels[name] = self.writer.register_channel(topic=name, message_encoding="jpeg" if name == CAM else "json",
                                                               schema_id=0)

    def write(self, timestamp_ns, sequence, messages):
        for topic, data in messages.items():
            self.writer.add_message(channel_id=self.channels[topic], log_time=timestamp_ns,
                                    publish_time=timestamp_ns, sequence=sequence,
                                    data=data if topic == CAM else json_bytes(data))

    def finish(self):
        self.writer.finish()


def frames(path, topics=(STATE, ACT, TASK, LABEL, CAM)):
    """Require unique messages at a common tick. Never pair with a nearby RGB frame."""
    topics = set(topics)
    with path.open("rb") as f:
        reader = make_reader(f, validate_crcs=True)
        tick, seq, group = None, None, {}
        for _, channel, msg in reader.iter_messages(topics=topics):
            if tick is None:
                tick, seq = msg.log_time, msg.sequence
            if msg.log_time != tick or msg.publish_time != tick or msg.sequence != seq or channel.topic in group:
                raise ValueError(f"{path.name}: unpaired, duplicated, or mis-timestamped message at {msg.log_time}")
            group[channel.topic] = msg.data if channel.topic == CAM else json.loads(msg.data)
            if group.keys() == topics:
                yield tick, seq, group
                tick, seq, group = None, None, {}
        if group:
            raise ValueError(f"{path.name}: incomplete final frame")
