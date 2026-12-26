import { createContext, useContext } from "react";
import type { RequestState } from "../hooks/useRequest";
import type { NetworkModel } from "../network/model";

export const NetworkContext = createContext<RequestState<NetworkModel>>({ status: "loading" });

/** The whole drug network, loaded once and shared by every page. */
export const useNetwork = () => useContext(NetworkContext);
