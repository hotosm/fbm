import { useEffect } from "react";

import { LoadingIndicator } from "@/features/activity/LoadingIndicator";
import { CompareView } from "@/features/compare/CompareView";
import { ExploreView } from "@/features/explore/ExploreView";
import { useProjectMap } from "@/features/project/useProjectMap";
import { TopBar } from "@/features/topbar/TopBar";
import { useRegisterSources } from "@/map/useRegisterSources";
import { useSession } from "@/state/session";
import { useUrlState } from "@/state/urlState";

export function App(): React.JSX.Element {
  const view = useSession((s) => s.view);
  const dataset = useSession((s) => s.dataset);
  const predictions = useSession((s) => s.predictions);
  const predictionList = useSession((s) => s.predictionList);
  const init = useSession((s) => s.init);

  useEffect(() => {
    void init();
  }, [init]);
  useRegisterSources(dataset, predictions, predictionList);
  useUrlState();
  const pm = useProjectMap();

  return (
    <div className="relative flex h-full flex-col overflow-hidden">
      <TopBar onPickProject={(id) => void pm.pick(id)} />
      {view === "compare" ? <CompareView pm={pm} /> : <ExploreView pm={pm} />}
      <LoadingIndicator />
    </div>
  );
}
