// SPDX-License-Identifier: LicenseRef-MITNC-1.0
pragma solidity ^0.8.28;

import {ERC20} from "@openzeppelin/contracts/token/ERC20/ERC20.sol";

/// @dev Test-only ERC-777-style token: calls `target` with `payload` while a transfer is in flight
/// to a chosen recipient. Used to try re-entering the escrow and the registry.
contract ReentrantToken is ERC20 {
    address public target;
    bytes public payload;
    address public hookRecipient;
    bool public armed;
    bool public lastCallSucceeded;
    bool public hookFired;

    constructor() ERC20("Reentrant", "RE") {}

    function mint(address to, uint256 amount) external {
        _mint(to, amount);
    }

    function arm(address target_, bytes calldata payload_, address recipient) external {
        target = target_;
        payload = payload_;
        hookRecipient = recipient;
        armed = true;
        hookFired = false;
    }

    function _update(address from, address to, uint256 value) internal override {
        super._update(from, to, value);
        if (armed && to == hookRecipient) {
            armed = false;
            hookFired = true;
            (bool ok,) = target.call(payload);
            lastCallSucceeded = ok;
        }
    }
}
