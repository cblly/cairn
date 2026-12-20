// SPDX-License-Identifier: LicenseRef-MITNC-1.0
pragma solidity ^0.8.28;

import {ERC20} from "@openzeppelin/contracts/token/ERC20/ERC20.sol";
import {ERC20Permit} from "@openzeppelin/contracts/token/ERC20/extensions/ERC20Permit.sol";

/// @notice Cairn's native token. The whole supply is minted once to the treasury at deployment.
/// There is no mint function, no burn function and no owner.
contract CairnToken is ERC20, ERC20Permit {
    uint256 public constant TOTAL_SUPPLY = 1_000_000_000 ether;

    error ZeroTreasury();

    constructor(address treasury) ERC20("Cairn", "CAIRN") ERC20Permit("Cairn") {
        if (treasury == address(0)) revert ZeroTreasury();
        _mint(treasury, TOTAL_SUPPLY);
    }
}
