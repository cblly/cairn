import { expect } from "chai";
import { ethers } from "hardhat";
import { E } from "./helpers";

describe("CairnToken", () => {
  it("mints the fixed supply once to the treasury", async () => {
    const [treasury, other] = await ethers.getSigners();
    const token = await (await ethers.getContractFactory("CairnToken")).deploy(treasury.address);
    expect(await token.totalSupply()).to.equal(E(1_000_000_000));
    expect(await token.balanceOf(treasury.address)).to.equal(E(1_000_000_000));
    expect(await token.balanceOf(other.address)).to.equal(0n);
    expect(await token.symbol()).to.equal("CAIRN");
    expect(await token.decimals()).to.equal(18n);
  });

  it("has no way to mint, burn or administer", async () => {
    const [treasury] = await ethers.getSigners();
    const token = await (await ethers.getContractFactory("CairnToken")).deploy(treasury.address);
    const names = token.interface.fragments.filter((f) => f.type === "function").map((f: any) => f.name);
    for (const banned of ["mint", "burn", "owner", "transferOwnership", "grantRole", "pause"]) {
      expect(names).to.not.include(banned);
    }
  });

  it("refuses a zero treasury", async () => {
    const f = await ethers.getContractFactory("CairnToken");
    await expect(f.deploy(ethers.ZeroAddress)).to.be.revertedWithCustomError(f, "ZeroTreasury");
  });

  it("supports permit", async () => {
    const [treasury, spender] = await ethers.getSigners();
    const token = await (await ethers.getContractFactory("CairnToken")).deploy(treasury.address);
    const net = await ethers.provider.getNetwork();
    const deadline = (await ethers.provider.getBlock("latest"))!.timestamp + 1000;
    const sig = await treasury.signTypedData(
      { name: "Cairn", version: "1", chainId: net.chainId, verifyingContract: await token.getAddress() },
      { Permit: [
        { name: "owner", type: "address" }, { name: "spender", type: "address" },
        { name: "value", type: "uint256" }, { name: "nonce", type: "uint256" }, { name: "deadline", type: "uint256" },
      ] },
      { owner: treasury.address, spender: spender.address, value: E(5), nonce: 0, deadline },
    );
    const { v, r, s } = ethers.Signature.from(sig);
    await token.permit(treasury.address, spender.address, E(5), deadline, v, r, s);
    expect(await token.allowance(treasury.address, spender.address)).to.equal(E(5));
  });
});
