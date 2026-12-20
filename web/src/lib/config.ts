const raw = import.meta.env.VITE_COORDINATOR_URL;

export const config = {
  coordinatorUrl: (raw && raw.trim() !== "" ? raw.trim() : "http://localhost:8000").replace(/\/+$/, ""),
  tokenSymbol: "CAIRN",
  tokenDecimals: 18,
};
