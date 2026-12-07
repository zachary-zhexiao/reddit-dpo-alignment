const browser = document.querySelector(".thread-browser");

if (browser) {
  const topics = [...browser.querySelectorAll(".topic")];
  const threads = topics.map((topic) =>
    document.getElementById(topic.hash.slice(1)),
  );

  function activate(index, focus = false) {
    topics.forEach((topic, i) => {
      topic.setAttribute("aria-selected", String(i === index));
      topic.tabIndex = i === index ? 0 : -1;
      threads[i].hidden = i !== index;
    });
    if (focus) topics[index].focus();
  }

  browser.querySelector(".topics").setAttribute("role", "tablist");
  topics.forEach((topic, index) => {
    const thread = threads[index];
    topic.setAttribute("role", "tab");
    topic.setAttribute("aria-controls", thread.id);
    thread.setAttribute("role", "tabpanel");
    thread.setAttribute("aria-labelledby", topic.id);
    thread.tabIndex = 0;

    topic.addEventListener("click", (event) => {
      event.preventDefault();
      activate(index);
      history.replaceState(null, "", topic.hash);
    });

    topic.addEventListener("keydown", (event) => {
      const next = {
        ArrowLeft: (index + topics.length - 1) % topics.length,
        ArrowRight: (index + 1) % topics.length,
        Home: 0,
        End: topics.length - 1,
      }[event.key];
      if (next === undefined) return;
      event.preventDefault();
      activate(next, true);
      history.replaceState(null, "", topics[next].hash);
    });
  });

  function syncTopic() {
    const index = topics.findIndex((topic) => topic.hash === location.hash);
    if (index !== -1) activate(index);
  }

  activate(0);
  syncTopic();
  window.addEventListener("hashchange", syncTopic);
}
