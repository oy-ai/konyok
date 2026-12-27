// SPDX-License-Identifier: Apache-2.0

import Metal

if let device = MTLCreateSystemDefaultDevice() {
    if device.supportsFamily(.apple7) {
        print("usable: \(device.name)")
    } else {
        print("unusable: \(device.name) has no Apple7 features (M1 or later)")
    }
} else {
    print("unusable: no device")
}
