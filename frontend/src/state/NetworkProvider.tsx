import type { ReactNode } from "react";
import { useRequest } from "../hooks/useRequest";
import { buildNetworkModel } from "../network/model";
import { getNetwork } from "../services/api";
import { NetworkContext } from "./network";

const loadNetwork = async () => buildNetworkModel(await getNetwork());

export function NetworkProvider({ children }: { children: ReactNode }) {
  return <NetworkContext value={useRequest(loadNetwork)}>{children}</NetworkContext>;
}
