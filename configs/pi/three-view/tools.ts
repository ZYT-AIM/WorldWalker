import registerMultiView from "../multi-view-tools.ts";

export default function register(pi: Parameters<typeof registerMultiView>[0],
                                 options?: Parameters<typeof registerMultiView>[2]) {
  registerMultiView(pi, "three-view", options);
}
