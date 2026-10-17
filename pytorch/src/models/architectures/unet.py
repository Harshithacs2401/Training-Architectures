import torch
import torch.nn as nn
import torch.nn.functional as F


class UNetModel(nn.Module):

    def __init__(self, num_classes=1):
        super().__init__()

        # -------------------------
        # Configuration
        # -------------------------

        input_channels = 3
        self.blocks = [[16, 16], [32, 32]]
        bottleneck_config = [64]

        # -------------------------
        # Encoder
        # -------------------------

        self.encoder_blocks = nn.ModuleList()
        self.pools = nn.ModuleList()

        in_channels = input_channels

        for block in self.blocks:
            layers = []

            for filters in block:
                layers.extend([
                    nn.Conv2d(
                        in_channels=in_channels,
                        out_channels=filters,
                        kernel_size=3,
                        padding=1,
                    ),
                    nn.ReLU(inplace=True),
                ])

                in_channels = filters

            self.encoder_blocks.append(
                nn.Sequential(*layers)
            )

            self.pools.append(
                nn.MaxPool2d(kernel_size=2)
            )

        # -------------------------
        # Bottleneck
        # -------------------------

        self.bottleneck = nn.ModuleList()

        for filters in bottleneck_config:
            self.bottleneck.append(
                nn.Sequential(
                    nn.Conv2d(
                        in_channels=in_channels,
                        out_channels=filters,
                        kernel_size=3,
                        padding=1,
                    ),
                    nn.ReLU(inplace=True),
                )
            )

            in_channels = filters

        # -------------------------
        # Decoder
        # -------------------------

        self.upsamples = nn.ModuleList()
        self.decoder_blocks = nn.ModuleList()

        for block in reversed(self.blocks):

            self.upsamples.append(
                nn.Upsample(
                    scale_factor=2,
                    mode="nearest",
                )
            )

            skip_channels = block[-1]
            layers = []

            in_channels = in_channels + skip_channels

            for filters in block:
                layers.extend([
                    nn.Conv2d(
                        in_channels=in_channels,
                        out_channels=filters,
                        kernel_size=3,
                        padding=1,
                    ),
                    nn.ReLU(inplace=True),
                ])

                in_channels = filters

            self.decoder_blocks.append(
                nn.Sequential(*layers)
            )

        # -------------------------
        # Output
        # -------------------------

        self.output_layer = nn.Conv2d(
            in_channels=in_channels,
            out_channels=num_classes,
            kernel_size=1,
        )

    def forward(self, x):

        skip_connections = []

        # -------------------------
        # Encoder
        # -------------------------

        for block, pool in zip(
            self.encoder_blocks,
            self.pools,
        ):
            x = block(x)

            skip_connections.append(x)

            x = pool(x)

        # -------------------------
        # Bottleneck
        # -------------------------

        for block in self.bottleneck:
            x = block(x)

        # -------------------------
        # Decoder
        # -------------------------

        for upsample, decoder_block in zip(
            self.upsamples,
            self.decoder_blocks,
        ):
            x = upsample(x)

            skip = skip_connections.pop()

            if x.shape[2:] != skip.shape[2:]:
                x = F.interpolate(
                    x,
                    size=skip.shape[2:],
                    mode="nearest",
                )

            x = torch.cat(
                [x, skip],
                dim=1,
            )

            x = decoder_block(x)

        # -------------------------
        # Output
        # -------------------------

        x = self.output_layer(x)

        return x