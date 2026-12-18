import registerViewTools from "../multi-view-tools.ts";

export default function register(pi: Parameters<typeof registerViewTools>[0],
                                 options?: Parameters<typeof registerViewTools>[2]) {
  registerViewTools(pi, "single-view", options);
}
