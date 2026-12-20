// SPDX-License-Identifier: LicenseRef-MITNC-1.0
pragma solidity ^0.8.28;

// Compiled so that the deploy script can put the admin role behind a delay.
import {TimelockController} from "@openzeppelin/contracts/governance/TimelockController.sol";
