"""Package a PNG stack and its merged preview as an 8-bit RGB Photoshop document."""

from PIL import Image


def save_layered_psd(png_paths, output_path):
    from psd_tools.constants import ChannelID, ColorMode, Compression
    from psd_tools.psd import PSD
    from psd_tools.psd.header import FileHeader
    from psd_tools.psd.image_data import ImageData
    from psd_tools.psd.layer_and_mask import (
        ChannelData, ChannelDataList, ChannelInfo, LayerAndMaskInformation, LayerInfo, LayerRecord,
    )

    sizes = []
    for path in png_paths:
        with Image.open(path) as source:
            sizes.append(source.size)
    if len(sizes) < 2:
        raise ValueError("A layered PSD needs at least two PNGs.")
    width, height = map(max, zip(*sizes))
    if max(width, height) > 30_000:
        raise ValueError("PSD supports up to 30,000 pixels per side.")
    header = FileHeader(channels=4, height=height, width=width, depth=8, color_mode=ColorMode.RGB)
    # A negative layer count marks the fourth merged channel as composite transparency.
    layers = LayerInfo(layer_count=-len(png_paths))
    merged = Image.new("RGBA", (width, height))
    for index, path in enumerate(png_paths, start=1):
        with Image.open(path) as source:
            rgba = source.convert("RGBA")
        record = LayerRecord(name=f"Layer {index}", right=rgba.width, bottom=rgba.height)
        channels = ChannelDataList()
        for band, channel_id in zip("RGBA", (0, 1, 2, ChannelID.TRANSPARENCY_MASK)):
            channel = ChannelData(compression=Compression.ZIP)
            channel.set_data(rgba.getchannel(band).tobytes(), rgba.width, rgba.height, header.depth)
            record.channel_info.append(ChannelInfo(id=channel_id))
            channels.append(channel)
        layers.layer_records.append(record)
        layers.channel_image_data.append(channels)
        merged.alpha_composite(rgba)

    # Photoshop stores merged RGB over white. Each layer above keeps straight RGBA.
    alpha = merged.getchannel("A")
    white = Image.new("RGB", merged.size, "white")
    white.paste(merged, mask=alpha)
    preview = ImageData(compression=Compression.RLE)
    preview.set_data([white.getchannel(band).tobytes() for band in "RGB"] + [alpha.tobytes()], header)
    document = PSD(
        header=header,
        image_data=preview,
        layer_and_mask_information=LayerAndMaskInformation(layer_info=layers),
    )
    handle = output_path.open("xb")
    try:
        with handle:
            document.write(handle)
    except BaseException:
        output_path.unlink(missing_ok=True)
        raise
