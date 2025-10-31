import torch
import torch.nn as nn
import torch.nn.functional as F

# -----------------------------------------------------       
# Create the class UNet
# -----------------------------------------------------
class UNet(nn.Module):
    def __init__(self, in_channels=1, out_channels=1, initial_channels=64, depth=5):
        """
        out_channels=1 -> binary segmentation (use BCEWithLogitsLoss)
        If you want CrossEntropyLoss, set out_channels=2.
        """
        super().__init__()
        self.depth = depth
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)

        self.down_convs = nn.ModuleList()
        self.up_trans = nn.ModuleList()
        self.up_convs = nn.ModuleList()

        # Down path
        in_features = in_channels
        out_features = initial_channels
        for _ in range(depth):
            self.down_convs.append(self._double_conv(in_features, out_features))
            in_features = out_features
            out_features *= 2

        # Bottleneck
        self.bottleneck = self._double_conv(in_features, out_features)

        # Up path
        up_in_channels = initial_channels * (2 ** depth)   # matches bottleneck out
        for i in range(depth - 1):
            skip_idx = depth - 2 - i
            skip_channels = initial_channels * (2 ** skip_idx)

            self.up_trans.append(
                nn.ConvTranspose2d(up_in_channels, skip_channels, kernel_size=2, stride=2)
            )
            # concat(ch_from_up, ch_from_skip) => 2*skip_channels
            self.up_convs.append(
                self._double_conv(2 * skip_channels, skip_channels)
            )
            up_in_channels = skip_channels

        self.out_conv = nn.Conv2d(up_in_channels, out_channels, kernel_size=1)

    @staticmethod
    def _double_conv(in_channels, out_channels):
        """(Conv -> BN -> ReLU) x 2"""
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        skips = []
        # Down
        for i in range(self.depth):
            x = self.down_convs[i](x)
            skips.append(x)
            if i < self.depth - 1:
                x = self.maxpool(x)

        # Bottleneck
        x = self.bottleneck(x)

        # Up
        for i in range(self.depth - 1):
            skip = skips[self.depth - 2 - i]
            x = self.up_trans[i](x)

            # Safety pad in case of odd sizes
            if x.size(2) != skip.size(2) or x.size(3) != skip.size(3):
                diffY = skip.size(2) - x.size(2)
                diffX = skip.size(3) - x.size(3)
                x = F.pad(x, [diffX // 2, diffX - diffX // 2,
                              diffY // 2, diffY - diffY // 2])

            x = torch.cat([x, skip], dim=1)
            x = self.up_convs[i](x)

        return self.out_conv(x)

def init_unet(weigths = 'None', in_channels=1, out_channels=1, initial_channels=64, depth=5):
    model = UNet(in_channels=in_channels, out_channels=out_channels, initial_channels=initial_channels, depth=depth)
    if weigths != None:
        ckpt = torch.load(weigths, map_location="cpu")
        # If it was trained with DataParallel and keys start with "module.", strip the prefix:
        if isinstance(ckpt, dict) and len(ckpt) and next(iter(ckpt)).startswith("module."):
            ckpt = {k.replace("module.", "", 1): v for k, v in ckpt.items()}
        print('Checkpoints of the preload_model {weigths}', len(ckpt))
        model.load_state_dict(ckpt, strict=True) 
    return model